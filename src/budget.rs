//! Host-owned accounting for a run. Only the provider endpoint reserves and settles.
use std::sync::Mutex;

use ikigai_core::{Error, Invocation, Result};
use serde_json::Value;

use crate::{optional_str, parse_max_tokens};

/// One in-memory allocation of input plus output tokens. Give one to
/// [`crate::space_with_budget`] per run, or share it across spaces in that run.
/// An outstanding request holds the balance until its usage is known.
#[derive(Debug)]
pub struct TokenBudget {
    state: Mutex<State>,
}

#[derive(Debug)]
struct State {
    available: u64,
    spent: u64,
}

impl TokenBudget {
    /// Allocate `tokens` for all asks sharing this budget.
    pub fn new(tokens: u64) -> Self {
        Self {
            state: Mutex::new(State {
                available: tokens,
                spent: 0,
            }),
        }
    }

    /// Tokens available to a new request. Zero while usage is outstanding or unknown.
    pub fn remaining(&self) -> u64 {
        self.state.lock().unwrap().available
    }

    /// Total reported usage, including overruns, saturated at `u64::MAX`.
    pub fn spent(&self) -> u64 {
        self.state.lock().unwrap().spent
    }
}

/// A caller can only narrow the host's allowance. Check before discovery,
/// then check again atomically at dispatch because another ask may have won.
pub(super) fn check(
    inv: &Invocation<'_>,
    budget: Option<&TokenBudget>,
) -> Result<(Option<u64>, Option<u64>)> {
    let limit = optional_str(inv, "token_limit")?
        .map(|s| {
            s.trim().parse::<u64>().map_err(|_| Error::InvalidArgument {
                name: "token_limit".into(),
                detail: "use a nonnegative whole number of input plus output tokens".into(),
            })
        })
        .transpose()?;
    let max = optional_str(inv, "max_tokens")?
        .map(parse_max_tokens)
        .transpose()?;
    if budget.is_some() || limit.is_some() {
        allowance(budget.map_or(u64::MAX, TokenBudget::remaining), limit, max)?;
    }
    Ok((limit, max))
}

fn allowance(balance: u64, limit: Option<u64>, max: Option<u64>) -> Result<u64> {
    let left = limit.unwrap_or(balance).min(balance);
    if left == 0 || max.is_some_and(|m| m > left) {
        return Err(Error::OverBudget {
            detail: format!(
                "LLM budget has {left} tokens left. Reduce max_tokens or request a larger allowance."
            ),
        });
    }
    Ok(left)
}

pub(super) struct Reservation<'a> {
    budget: Option<&'a TokenBudget>,
    balance: u64,
    pub limit: u64,
}

impl<'a> Reservation<'a> {
    /// No tokenizer is available to bound the input. Hold the entire balance
    /// across I/O, without holding a lock across await. A canceled dispatch or
    /// unreadable answer cannot release a potentially spent balance.
    pub fn reserve(
        budget: Option<&'a TokenBudget>,
        limit: Option<u64>,
        max: Option<u64>,
    ) -> Result<Self> {
        let mut state = budget.map(|b| b.state.lock().unwrap());
        let balance = state.as_ref().map_or(u64::MAX, |s| s.available);
        let limit = allowance(balance, limit, max)?;
        if let Some(s) = state.as_mut() {
            s.available = 0;
        }
        Ok(Self {
            budget,
            balance,
            limit,
        })
    }

    pub fn settle(self, usage: &Value) -> Result<()> {
        let used = match usage.get("total_tokens") {
            Some(total) => total.as_u64(),
            None => usage["prompt_tokens"]
                .as_u64()
                .and_then(|prompt| prompt.checked_add(usage["completion_tokens"].as_u64()?)),
        }
        .ok_or_else(|| {
            Error::Refused(
                "LLM usage is missing or invalid. Use a provider that reports total_tokens. \
                 No reserved tokens were released."
                    .into(),
            )
        })?;
        if let Some(budget) = self.budget {
            let mut state = budget.state.lock().unwrap();
            state.spent = state.spent.saturating_add(used);
            state.available = self.balance.saturating_sub(used);
        }
        if used > self.limit {
            return Err(Error::OverBudget {
                detail: format!(
                    "The model used {used} tokens with {} tokens left before the call. \
                     This call has 0 tokens left. Request a larger allowance.",
                    self.limit
                ),
            });
        }
        Ok(())
    }
}
