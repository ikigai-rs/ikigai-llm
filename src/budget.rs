//! Host-owned accounting for a run. Only the provider endpoint reserves and settles.
use std::{num::NonZeroU64, sync::Mutex};

use ikigai_core::{Error, Invocation, Result};
use serde_json::Value;

use crate::{chat::Chat, optional_str, parse_max_tokens};

const DEFAULT_REPLY: u64 = 1024;

/// One in-memory allocation of input plus output tokens. Give one to
/// [`crate::space_with_budget`] per run, or share it across spaces in that run.
#[derive(Debug)]
pub struct TokenBudget {
    state: Mutex<State>,
    default_reply: u64,
}

#[derive(Debug)]
struct State {
    limit: u64,
    held: u64,
    spent: u64,
}

impl State {
    fn available(&self) -> u64 {
        self.limit
            .saturating_sub(self.spent)
            .saturating_sub(self.held)
    }
}

impl TokenBudget {
    /// Allocate `tokens` for all asks sharing this budget.
    pub fn new(tokens: u64) -> Self {
        Self {
            state: Mutex::new(State {
                limit: tokens,
                held: 0,
                spent: 0,
            }),
            default_reply: DEFAULT_REPLY,
        }
    }

    /// Set the output limit sent when a caller omits `max_tokens` (default 1,024).
    pub fn with_default_max_tokens(mut self, tokens: NonZeroU64) -> Self {
        self.default_reply = tokens.get();
        self
    }

    /// Tokens available for new requests after outstanding estimates.
    pub fn remaining(&self) -> u64 {
        self.state.lock().unwrap().available()
    }

    /// Reported usage plus estimates for uncertain outcomes, saturated at `u64::MAX`.
    pub fn spent(&self) -> u64 {
        self.state.lock().unwrap().spent
    }
}

/// Compute the same estimate before discovery and at admission. Count compact
/// JSON bytes (including schemas, escapes and history) plus template overhead.
/// This is a conservative heuristic, not a provider-specific tokenizer.
pub(super) struct Plan<'a> {
    budget: Option<&'a TokenBudget>,
    pub max_tokens: Option<u64>,
    estimate: Option<u128>,
    call_limit: u64,
}

impl<'a> Plan<'a> {
    pub fn read(
        inv: &Invocation<'_>,
        chat: &Chat<'_>,
        budget: Option<&'a TokenBudget>,
    ) -> Result<Self> {
        let limit = optional_str(inv, "token_limit")?
            .map(|s| {
                s.trim().parse::<u64>().map_err(|_| Error::InvalidArgument {
                    name: "token_limit".into(),
                    detail: "use a nonnegative whole number of input plus output tokens".into(),
                })
            })
            .transpose()?;
        let mut max_tokens = optional_str(inv, "max_tokens")?
            .map(parse_max_tokens)
            .transpose()?;
        let estimate = if budget.is_some() || limit.is_some() {
            let reply = *max_tokens
                .get_or_insert_with(|| budget.map_or(DEFAULT_REPLY, |b| b.default_reply));
            let mut input = 16;
            for list in std::iter::once(&chat.messages).chain(chat.tools.as_ref()) {
                input += serde_json::to_vec(list)
                    .expect("JSON values serialize")
                    .len() as u64
                    + 16 * list.len() as u64;
            }
            // Widen before adding so even u64::MAX as the reply limit
            // gets the usual refusal with the available and held amounts.
            Some(u128::from(input) + u128::from(reply))
        } else {
            None
        };
        let plan = Self {
            budget,
            max_tokens,
            estimate,
            call_limit: limit.unwrap_or(u64::MAX),
        };
        let state = budget.map(|b| b.state.lock().unwrap());
        plan.check(state.as_deref())?;
        Ok(plan)
    }

    pub fn metered(&self) -> bool {
        self.estimate.is_some()
    }

    fn check(&self, state: Option<&State>) -> Result<()> {
        let available = state.map_or(u64::MAX, State::available);
        let held = state.map_or(0, |s| s.held);
        let left = self.call_limit.min(available);
        if let Some(estimate) = self.estimate.filter(|&n| n > u128::from(left)) {
            let holds = state.map_or_else(String::new, |s| {
                let unspent = s.limit.saturating_sub(s.spent);
                format!(" Other calls hold {held} of the run's {unspent} unspent tokens.")
            });
            return Err(Error::OverBudget {
                detail: format!(
                    "This ask needs an estimated {estimate} tokens with {left} tokens left for this call.{holds} \
                     Shorten the input, reduce max_tokens or request a larger allowance."
                ),
            });
        }
        Ok(())
    }

    pub fn reserve(self) -> Result<Option<Reservation<'a>>> {
        let Some(estimate) = self.estimate else {
            return Ok(None);
        };
        // read() already checked the estimate against a u64 allowance.
        let estimate = u64::try_from(estimate).expect("estimate fits the call allowance");
        if let Some(b) = self.budget {
            let mut state = b.state.lock().unwrap();
            self.check(Some(&state))?;
            state.held += estimate;
        }
        Ok(Some(Reservation {
            budget: self.budget,
            estimate,
            call_limit: self.call_limit,
        }))
    }
}

pub(super) struct Reservation<'a> {
    budget: Option<&'a TokenBudget>,
    estimate: u64,
    call_limit: u64,
}

#[derive(Default)]
pub(super) struct Charge {
    pub overrun: u64,
    pub estimate: Option<u64>,
}

impl Reservation<'_> {
    // Settle against current spend, never a snapshot from before other calls.
    fn charge(&mut self, used: u64) -> u64 {
        let mut left = self.call_limit;
        if let Some(budget) = self.budget.take() {
            let mut state = budget.state.lock().unwrap();
            state.held -= self.estimate;
            left = left.min(state.limit.saturating_sub(state.spent));
            state.spent = state.spent.saturating_add(used);
        }
        used.saturating_sub(left)
    }

    pub fn refund(mut self) {
        self.charge(0);
    }

    pub fn settle(mut self, usage: &Value) -> Charge {
        // A successful generation cannot cost zero input plus output tokens.
        let count = reported(usage).filter(|&n| n > 0);
        Charge {
            overrun: self.charge(count.unwrap_or(self.estimate)),
            estimate: count.is_none().then_some(self.estimate),
        }
    }

    pub fn failed(mut self, status: u16, body: &[u8]) {
        let used = serde_json::from_slice::<Value>(body)
            .ok()
            .and_then(|v| reported(&v["usage"]));
        if let Some(tokens) = used {
            self.charge(tokens);
        } else if status < 500 {
            self.refund();
        }
    }
}

impl Drop for Reservation<'_> {
    // Cancellation, unreadable replies and ambiguous transport failures may
    // all follow a paid generation. Only the outstanding estimate is at risk.
    fn drop(&mut self) {
        self.charge(self.estimate);
    }
}

fn reported(usage: &Value) -> Option<u64> {
    usage["total_tokens"].as_u64().or_else(|| {
        usage["prompt_tokens"]
            .as_u64()?
            .checked_add(usage["completion_tokens"].as_u64()?)
    })
}

// The transport seam reports strings. Only recognize specific pre-send
// failures. Unclassified disconnects and timeouts retain their estimate.
pub(super) fn never_connected(error: &Error, url: &str) -> bool {
    let Error::Unavailable(reason) = error else {
        return false;
    };
    let words = reason.replace(url, "").to_ascii_lowercase();
    [
        "connection refused",
        "econnrefused",
        "dns error",
        "dns lookup failed",
        "dns lookup error",
        "dns resolution",
        "dns failed",
        "cannot resolve host",
        "name does not resolve",
        "unknown host",
        "dns failure",
        "failed to lookup address",
        "failed to resolve",
        "could not resolve host",
        "name or service not known",
        "nodename nor servname",
        "no such host",
        "name resolution",
        "enotfound",
    ]
    .iter()
    .any(|phrase| words.contains(phrase))
}
