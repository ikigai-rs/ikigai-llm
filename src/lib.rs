//! `ikigai-llm` — flexible LLM inference as ROC resources.
//!
//! One **front-facing grammar** (`urn:llm:ask`) backed by pluggable **backend
//! modules**, each also directly addressable (`urn:llm:<provider>:ask`). The
//! facade resolves *which* backend to use (a `provider=` arg, else the configured
//! default) and **re-issues** the request to that backend through the kernel — so
//! the backend's cache validity and golden threads propagate to the facade's
//! result for free.
//!
//! This is the imperative seed of the interception/rewrite keystone: a static
//! alias is a [`Rewrite`](ikigai_core::Rewrite) space, but selection that must
//! read arguments or config is expressed as an endpoint whose `invoke` does the
//! rewrite. A good `AskFacade` is a candidate to generalize into the declarative
//! overlay primitive later.
//!
//! ## Chat completions
//! A single **OpenAI-compatible chat backend** over REST. That one shape covers
//! Ollama, vLLM, `llama.cpp`'s server, `mlx_lm.server`, and LM Studio — they
//! differ only in `base_url`, `default_model`, and whether a key is needed. The
//! facade already dispatches by provider, so more backends slot in behind the
//! same front grammar without changing it. Conversations and single prompts are `urn:cap:net`-gated.
//! Tool calls are returned as data. Hosts can mount a [`TokenBudget`] per run.
//! Unmetered text bodies stream OpenAI-compatible SSE deltas. Bytes callers
//! collect under the run's byte budget. JSON and metered replies stay buffered.
//! Generation is non-deterministic, so results
//! are uncacheable by default (deterministic caching is a later slice).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use async_trait::async_trait;
use ikigai_core::{
    ArgSpec, Body, Description, Endpoint, EndpointSpace, Error, Exact, FailureClass, InputGroup,
    Invocation, Iri, ReprType, Representation, Request, Result, Verb,
};
use ikigai_http::{HttpRequest, HttpResponse, HttpTransport, Method, DEFAULT_MAX_RESPONSE_BYTES};
use serde::Deserialize;
use serde_json::{json, Value};

mod budget;
mod chat;
mod embed;
mod streaming;

pub use budget::TokenBudget;
pub use chat::{FunctionCall, ToolCall};
pub use embed::{EmbedBackend, EmbedFacade};

/// The capability every backend call requires — reaching a server, even on
/// localhost, is a network act. Declared in the **wildcard form** (the
/// constitution's rule for parameterized ACL families): the manifold offers the
/// action to any capability holding SOME `urn:cap:net:*` grant, and the kernel's
/// baseline `requires` enforcement (core ≥ 0.1.49) passes it on the same
/// predicate; `require_net` then checks the actual host and port against the
/// grant — the declared floor, the per-host ceiling.
const CAP_NET: &str = "urn:cap:net:*";

/// The scope that lets a caller USE `provider` when its key lives in
/// ikigai-secret: `urn:cap:llm:use:<provider>`. A provider naming an
/// `api_key_secret` declares it on every action that sends the key (beside
/// `urn:cap:net:*`), and the key is read only for a caller holding it, through the
/// host's [`SecretReader`] — never under the caller's own authority, so the grant
/// that lets a caller use the key is not a grant that returns it (ledger #2706).
pub fn use_scope(provider: &str) -> String {
    format!("urn:cap:llm:use:{provider}")
}

/// A read-only secret resolver the HOST hands this module for the provider keys
/// it configured (the same injection discipline the [`HttpTransport`] gets, and
/// the shape `ikigai-meeting` takes). The host reads its own secret store on its
/// own authority, typically over the `ikigai_secret::Backend` that also backs
/// `urn:secret:*`; this module asks it only for a provider's `api_key_secret`, and
/// only once the caller holds that provider's [`use_scope`]. So no caller needs
/// `urn:cap:secret:read:<name>`, the grant that would hand it the raw key.
///
/// Sync because a keystore `get` is a fast blocking call (as ikigai-secret's
/// own `Backend` is). An absent secret should answer [`Error::NotFound`]; any
/// error the host returns keeps its class and is named by provider and secret,
/// so it must not carry the value.
pub trait SecretReader: Send + Sync {
    /// The bytes of the secret named `name`.
    fn read(&self, name: &str) -> Result<Vec<u8>>;
}

impl std::fmt::Debug for dyn SecretReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SecretReader")
    }
}

/// The golden thread every **config-derived** cacheable representation depends
/// on — `urn:llm:config` itself, a pinned provider's `urn:llm:<provider>:model`,
/// and `urn:llm:models` and `urn:llm:select` when answering them asked no
/// server anything. The registry is read once at
/// kernel construction, so today nothing cuts it and a restart is the only
/// reload; naming the thread is what makes those results cuttable at all. A
/// host that grows live reload cuts ONE thread (`Kernel::cut("urn:llm:config")`,
/// or `urn:kernel:cut`) and every derived representation recomputes — including
/// a copy cached on the far side of a mount, which an empty thread set would
/// have served forever.
const CONFIG_THREAD: &str = "urn:llm:config";

/// The XSD datatypes the inputs declare. A prompt, a model id, a provider name
/// and a `needs=` expression are strings (`needs` has a grammar of its own,
/// stated in its summary — `ArgSpec` has no spelling for one); a temperature is
/// a double; a token budget is a positive integer.
const XSD_STRING: &str = "http://www.w3.org/2001/XMLSchema#string";
const XSD_DOUBLE: &str = "http://www.w3.org/2001/XMLSchema#double";
const XSD_NON_NEGATIVE_INTEGER: &str = "http://www.w3.org/2001/XMLSchema#nonNegativeInteger";
const XSD_POSITIVE_INTEGER: &str = "http://www.w3.org/2001/XMLSchema#positiveInteger";

/// A backend's capability profile — the traits selection reasons over. Facts
/// arrive at three strengths: **annotations** (an alignment graph, authoritative
/// — may override, loudly) > **declared** (config-authored) > **discovered**
/// (Ollama's `/api/show` and an OpenAI-compat `/v1/models` listing, fills gaps
/// only).
///
/// **Two axes cut this set, and they are not the same axis.**
///
/// * *Use* — selection **routes** on `context`, `modalities`, `tools`, `json`,
///   `cost`, `vendor` and `batch_at`: a wrong value misroutes work. Only
///   `params` is display.
/// * *Provenance* — who is a trustworthy witness. `context`, `modalities`,
///   `tools` and `json` are the SERVER's to know (a hand-written value that
///   survives a model swap silently misroutes work), so discovery fills gaps
///   from Ollama's `/api/show` and an OpenAI-compat `/v1/models` listing.
///   `cost`, `vendor` and `batch_at` are **declared-only** — never discovered,
///   because they are exactly the axes a policy excludes on and a server that
///   self-reports past a policy has laundered itself; see the private `listing_caps`.
///
/// This crate long called the second group *governance* as though that meant
/// "not routed on". It never did — `vendor!=openai` routes. The word names the
/// **provenance**, not the use, and `batch_at` (a routing trait no endpoint on
/// earth advertises) is what forced the distinction into the open.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Eq)]
// An unknown key is refused, not ignored: `batchat` (for `batchAt`) loaded as
// "no load shape declared", the silence `batchAt: 0` is refused for.
#[serde(deny_unknown_fields)]
pub struct Caps {
    /// Context window, in tokens.
    #[serde(default)]
    pub context: Option<u64>,
    /// Input modalities, e.g. `["text"]` or `["text", "vision"]`.
    #[serde(default)]
    pub modalities: Vec<String>,
    /// Supports tool / function calling.
    #[serde(default)]
    pub tools: Option<bool>,
    /// Supports a structured-output (JSON) mode.
    #[serde(default)]
    pub json: Option<bool>,
    /// Cost tier: `local` | `cheap` | `premium`.
    #[serde(default)]
    pub cost: Option<String>,
    /// The service behind the endpoint (`ollama`, `openai`, `anthropic`, `mlx`, …)
    /// — the governance axis: `vendor!=openai` in a `needs=` expression excludes
    /// it, and a provider that *didn't declare* a vendor can't pass the exclusion
    /// (it might be that vendor).
    #[serde(default)]
    pub vendor: Option<String>,
    /// Display-only parameter count, e.g. `"3B"`, `"70B"`.
    #[serde(default)]
    pub params: Option<String>,
    /// **Load shape** — the number of concurrent in-flight requests at or above
    /// which this backend is the throughput winner. A continuous-batching server
    /// declares the width at which its batching starts paying; a serializing
    /// backend declares nothing.
    ///
    /// A *routing* trait — the axis on which local backends most differ, and one
    /// no caller can express by naming a model. Measured on plasma 2026-08-18,
    /// same model (Qwen3 27B) either side, aggregate tok/s: at one request
    /// Ollama 53.0 against a batching MLX server's 28.9; at three, 35.7 against
    /// 46.7; at ten the batching server finished the work in 17.9s against
    /// 49.3s. A fan-out that lands on the serializing backend costs ~3× the wall
    /// clock; a single ask that lands on the batching one costs ~1.8×.
    ///
    /// **Declared-only, and deliberately without a default.** No
    /// OpenAI-compatible endpoint advertises whether it batches — `/v1/models`
    /// has no field for it and `/api/show` never mentions it — so there is
    /// nothing to discover and nothing to correct a wrong guess with. The
    /// crossover above landed at 2, but that is one machine, one model, one
    /// prompt length and one quantization pair (an 18.2GB Ollama blob against
    /// ~15GB resident MLX weights — not byte-identical). It is a *measurement*,
    /// not a constant of nature, so the operator declares it per provider in
    /// `llm.json` the way `cost` and `vendor` are declared. A provider that
    /// declared none is **unknown**, and unknown satisfies no `batchAt<=`
    /// requirement — the `vendor` rule exactly: a backend that never claimed to
    /// batch must not be handed a fan-out on the strength of its silence.
    #[serde(default, rename = "batchAt", alias = "batch_at")]
    pub batch_at: Option<u32>,
}

/// Configuration for an OpenAI-compatible chat backend. One shape covers Ollama,
/// vLLM, `llama.cpp`'s server, `mlx_lm.server`, and LM Studio.
#[derive(Clone, Debug)]
pub struct OpenAiConfig {
    /// The IRI segment this backend binds under (`urn:llm:<provider>:ask`) and the
    /// value the facade defaults to. e.g. `"ollama"`.
    pub provider: String,
    /// Base URL up to (not including) `/chat/completions`,
    /// e.g. `"http://localhost:11434/v1"`.
    pub base_url: String,
    /// Model used when a request doesn't name one — or **`None`**, meaning this
    /// provider names the **server**, not the model: the model is discovered
    /// from the backend on each resolve (see [`OpenAiConfig::discovering`]).
    pub default_model: Option<String>,
    /// Bearer token, if the endpoint needs one. Local runtimes usually don't.
    /// It must be an RFC 6750 §2.1 `b64token` (letters, digits and `-._~+/`, then
    /// any `=`), as every provider-issued key is: [`Registry::from_json`] refuses
    /// one that is not, and so does every request to a provider built in code
    /// with one, before anything is sent. Neither refusal quotes the key.
    ///
    /// **Deprecated in a registry file** in favor of [`api_key_secret`]: a key
    /// written inline sits in plain text in the JSON. [`Registry::from_json`]
    /// still loads one, and logs a deprecation line naming the provider (never
    /// the key).
    ///
    /// [`api_key_secret`]: OpenAiConfig::api_key_secret
    pub api_key: Option<String>,
    /// The **name** of an `ikigai-secret` secret holding the Bearer token, e.g.
    /// `"openai-api-key"`. Resolved at request time through the host's
    /// [`SecretReader`] ([`secrets`](OpenAiConfig::secrets)), and only for a
    /// caller holding this provider's [`use_scope`], which every action that sends
    /// the key declares: a caller without it is refused, and no caller needs a
    /// grant that would read the key itself. The key is never held in the
    /// registry, cached, or reported. A secret that cannot be read refuses the
    /// request naming the secret, never its value. Exclusive with
    /// [`api_key`](OpenAiConfig::api_key).
    pub api_key_secret: Option<String>,
    /// The host's reader for [`api_key_secret`](OpenAiConfig::api_key_secret).
    /// [`space_with_secrets`] sets it on every provider; a keyed provider without
    /// one refuses every request that would send its key. `None` from
    /// [`Registry::from_json`] and the constructors.
    pub secrets: Option<Arc<dyn SecretReader>>,
    /// The declared capability profile (what `urn:llm:models` reports and
    /// selection will reason over). Empty by default.
    pub caps: Caps,
    /// Whether `urn:llm:<provider>:embed` may send text to this provider although it
    /// does not declare `cost: "local"` (`"embed_remote": true` in a registry file).
    /// `false` by default: text is embedded by a local model only unless the
    /// configuration says otherwise.
    pub embed_remote: bool,
}

impl OpenAiConfig {
    /// A local Ollama on its OpenAI-compatible endpoint (no key needed).
    pub fn ollama(default_model: impl Into<String>) -> Self {
        OpenAiConfig {
            provider: "ollama".to_string(),
            base_url: "http://localhost:11434/v1".to_string(),
            default_model: Some(default_model.into()),
            api_key: None,
            api_key_secret: None,
            secrets: None,
            caps: Caps {
                cost: Some("local".to_string()),
                vendor: Some("ollama".to_string()),
                ..Caps::default()
            },
            embed_remote: false,
        }
    }

    /// A provider that names the **server**, not the model: whatever that server
    /// is serving right now answers, and a model swap behind it needs no config
    /// edit and no host restart. `caps` still carries the **declared** governance
    /// (`cost`, `vendor`) — those are never taken from the server's self-report.
    pub fn discovering(provider: impl Into<String>, base_url: impl Into<String>) -> Self {
        OpenAiConfig {
            provider: provider.into(),
            base_url: base_url.into(),
            default_model: None,
            api_key: None,
            api_key_secret: None,
            secrets: None,
            caps: Caps::default(),
            embed_remote: false,
        }
    }
}

/// A set of configured providers plus the default the facade routes to when a
/// request names none. Built from compiled defaults ⊕ an optional hand-editable
/// file — the load-time form of the "logical URI aliases to file-or-code" pattern.
#[derive(Clone, Debug)]
pub struct Registry {
    /// The provider `urn:llm:ask` routes to when a request names none.
    pub default: String,
    /// Every configured backend; each is bound at `urn:llm:<provider>:ask`.
    pub providers: Vec<OpenAiConfig>,
}

impl Registry {
    /// A single-provider registry (that provider becomes the default).
    pub fn single(config: OpenAiConfig) -> Self {
        Registry {
            default: config.provider.clone(),
            providers: vec![config],
        }
    }

    /// Parse a registry from JSON (the hand-editable config file):
    ///
    /// ```json
    /// { "default": "fast",
    ///   "providers": {
    ///     "fast":   { "base_url": "http://localhost:11434/v1", "model": "llama3.2:3b" },
    ///     "server": { "base_url": "http://localhost:8000/v1",
    ///                 "caps": { "cost": "local", "vendor": "mlx" } },
    ///     "remote": { "base_url": "https://api.example.com/v1", "model": "gpt-4o",
    ///                 "api_key_secret": "remote-api-key" }
    ///   } }
    /// ```
    ///
    /// **A key is named, not written.** `api_key_secret` names an `ikigai-secret`
    /// secret, read at request time through the host's [`SecretReader`] (see
    /// [`space_with_secrets`]) for a caller holding the provider's [`use_scope`]. An inline
    /// `api_key` still loads, but is deprecated: it logs one line per provider
    /// on stderr naming the provider (never the key).
    ///
    /// **`model` is optional.** An entry that omits it names the *server*: the
    /// model is discovered from the backend per resolve, so swapping the model
    /// behind a server needs no config edit and no restart (the registry is read
    /// once at kernel construction — there is no watcher). Declared `caps` still
    /// win over anything the server says about itself.
    ///
    /// **Refused at load**, naming what is wrong rather than loading a registry
    /// that misroutes in silence: an unknown key at any level (`batchat`,
    /// `modle`), a `cost` outside `local` | `cheap` | `premium`, `batchAt: 0`,
    /// an `api_key` that is not an RFC 6750 Bearer token (named by provider, the
    /// key never quoted), a provider giving both `api_key` and `api_key_secret`,
    /// an `api_key_secret` that cannot name a secret (empty, beginning with `-`,
    /// or not an IRI segment), and a `default` that names no configured provider.
    pub fn from_json(json: &str) -> Result<Self> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Entry {
            base_url: String,
            #[serde(default, alias = "default_model")]
            model: Option<String>,
            #[serde(default)]
            api_key: Option<String>,
            #[serde(default)]
            api_key_secret: Option<String>,
            #[serde(default)]
            caps: Caps,
            #[serde(default)]
            embed_remote: bool,
        }
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Doc {
            default: String,
            providers: BTreeMap<String, Entry>,
        }
        let doc: Doc = serde_json::from_str(json)
            .map_err(|e| Error::Endpoint(format!("urn:llm:config: invalid JSON: {e}")))?;
        let providers: Vec<OpenAiConfig> = doc
            .providers
            .into_iter()
            .map(|(name, e)| OpenAiConfig {
                provider: name,
                base_url: e.base_url,
                default_model: e.model,
                api_key: e.api_key,
                api_key_secret: e.api_key_secret,
                secrets: None,
                caps: e.caps,
                embed_remote: e.embed_remote,
            })
            .collect();
        // A declared load shape is a concurrency, so 0 is not a small value —
        // it is a nonsense one, and `batchAt: 0` would silently match every
        // fan-out width. Fail the whole config rather than route on it. (A
        // non-numeric value never reaches here: serde rejects it above, which
        // is the same loudness by a different door.)
        if let Some(bad) = providers.iter().find(|p| p.caps.batch_at == Some(0)) {
            return Err(Error::Endpoint(format!(
                "urn:llm:config: provider `{}` declares `batchAt: 0` — the batching \
                 threshold is a number of concurrent requests, so the smallest \
                 meaningful value is 1",
                bad.provider
            )));
        }
        // A cost tier outside the vocabulary would load, then satisfy no
        // `cost` requirement and sort last — the silent misroute the query side
        // already refuses ("a typo must not mis-select"). Refused here the same.
        if let Some(bad) = providers.iter().find(|p| {
            p.caps
                .cost
                .as_deref()
                .is_some_and(|c| cost_rank(c).is_none())
        }) {
            return Err(Error::Endpoint(format!(
                "urn:llm:config: provider `{}` declares `cost: {}` — the tiers are \
                 local, cheap and premium",
                bad.provider,
                bad.caps.cost.as_deref().unwrap_or_default()
            )));
        }
        // A key that is not a Bearer token would load, then fail every request to
        // its provider (or, before ledger #1874, ride a CR/LF into a second
        // header). Refused here the same, naming the provider and the rule only.
        for p in &providers {
            if let Some(key) = &p.api_key {
                bearer(&p.provider, key)?;
            }
        }
        // A key named twice has no answer to "which one is sent?". A secret name
        // that cannot name a secret would load, then refuse every request.
        for p in &providers {
            if let Some(name) = &p.api_key_secret {
                if p.api_key.is_some() {
                    return Err(Error::Endpoint(format!(
                        "urn:llm:config: provider `{}` gives both `api_key` and \
                         `api_key_secret` — keep only `api_key_secret`",
                        p.provider
                    )));
                }
                secret_iri(&p.provider, name)?;
            }
        }
        // A default naming no provider would load, fail every unrouted ask, and
        // have the trait graph assert a route to a backend that does not exist.
        if !providers.iter().any(|p| p.provider == doc.default) {
            let names: Vec<&str> = providers.iter().map(|p| p.provider.as_str()).collect();
            return Err(Error::Endpoint(format!(
                "urn:llm:config: `default` names `{}`, which is not a configured \
                 provider (providers: {})",
                doc.default,
                names.join(", ")
            )));
        }
        // Deprecated, still working: an inline key is plain text in this file.
        // Logged after every refusal above, so a registry that does not load
        // logs nothing. The line names the provider, never the key.
        for p in providers.iter().filter(|p| p.api_key.is_some()) {
            eprintln!(
                "urn:llm:config: provider `{}` keeps its api_key inline in the registry, \
                 which is deprecated: store the key in ikigai-secret and name it with \
                 `api_key_secret`",
                p.provider
            );
        }
        Ok(Registry {
            default: doc.default,
            providers,
        })
    }
}

/// An annotation overrode a declared value — reported so the host can log the
/// conflict (annotations are authoritative, but never silently).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnnotationConflict {
    /// The provider whose trait was overridden.
    pub provider: String,
    /// The trait, e.g. `vendor`, `context`.
    pub trait_name: String,
    /// What the config declared.
    pub declared: String,
    /// What the annotation asserts (now in effect).
    pub annotated: String,
}

impl Registry {
    /// Apply annotation facts — triples from an alignment/annotation graph that
    /// complete or correct under-specified provider descriptions.
    ///
    /// Each fact is `(subject, predicate, object)`: the subject is a backend IRI
    /// (`urn:llm:<name>:ask`, as emitted by `urn:llm:models`) or a bare provider
    /// name; the predicate is an `ik:` trait (full IRI, `ik:`-prefixed, or bare —
    /// `vendor` · `cost` · `context` · `tools` · `jsonMode`/`json` · `modality` ·
    /// `params`). **Annotations are authoritative**: they fill gaps AND override
    /// declared values — every override is returned as an [`AnnotationConflict`]
    /// for the host to log. `modality` facts union in (never a conflict); unknown
    /// subjects and predicates are ignored (an annotation graph may say more
    /// about the world than this registry knows).
    pub fn apply_annotations<S: AsRef<str>>(
        &mut self,
        facts: &[(S, S, S)],
    ) -> Vec<AnnotationConflict> {
        fn local_name(predicate: &str) -> &str {
            let p = predicate
                .rsplit_once('#')
                .map_or(predicate, |(_, local)| local);
            p.rsplit_once(':').map_or(p, |(_, local)| local)
        }
        let mut conflicts = Vec::new();
        for (subject, predicate, object) in facts {
            let (subject, object) = (subject.as_ref(), object.as_ref().to_string());
            let Some(provider) = self.providers.iter_mut().find(|p| {
                subject == p.provider || subject == format!("urn:llm:{}:ask", p.provider)
            }) else {
                continue;
            };
            let mut set_str = |field: &mut Option<String>, name: &str, value: String| {
                if let Some(old) = field.as_deref() {
                    if old != value {
                        conflicts.push(AnnotationConflict {
                            provider: provider.provider.clone(),
                            trait_name: name.to_string(),
                            declared: old.to_string(),
                            annotated: value.clone(),
                        });
                    }
                }
                *field = Some(value);
            };
            match local_name(predicate.as_ref()) {
                "vendor" => set_str(&mut provider.caps.vendor, "vendor", object),
                "cost" => set_str(&mut provider.caps.cost, "cost", object),
                "params" => set_str(&mut provider.caps.params, "params", object),
                "context" => {
                    if let Ok(n) = object.parse::<u64>() {
                        if let Some(old) = provider.caps.context {
                            if old != n {
                                conflicts.push(AnnotationConflict {
                                    provider: provider.provider.clone(),
                                    trait_name: "context".to_string(),
                                    declared: old.to_string(),
                                    annotated: object,
                                });
                            }
                        }
                        provider.caps.context = Some(n);
                    }
                }
                "tools" | "jsonMode" | "json" => {
                    if let Ok(b) = object.parse::<bool>() {
                        let field = if local_name(predicate.as_ref()) == "tools" {
                            &mut provider.caps.tools
                        } else {
                            &mut provider.caps.json
                        };
                        let name = if local_name(predicate.as_ref()) == "tools" {
                            "tools"
                        } else {
                            "json"
                        };
                        if let Some(old) = *field {
                            if old != b {
                                conflicts.push(AnnotationConflict {
                                    provider: provider.provider.clone(),
                                    trait_name: name.to_string(),
                                    declared: old.to_string(),
                                    annotated: object,
                                });
                            }
                        }
                        *field = Some(b);
                    }
                }
                // The declared-only load shape. An annotation graph is
                // operator-authored, which is exactly the provenance this trait
                // requires — so it may set and correct it, where a server may not.
                "batchAt" | "batch_at" => {
                    if let Ok(n) = object.parse::<u32>() {
                        if n >= 1 {
                            if let Some(old) = provider.caps.batch_at {
                                if old != n {
                                    conflicts.push(AnnotationConflict {
                                        provider: provider.provider.clone(),
                                        trait_name: "batchAt".to_string(),
                                        declared: old.to_string(),
                                        annotated: object,
                                    });
                                }
                            }
                            provider.caps.batch_at = Some(n);
                        }
                    }
                }
                // Additive: modalities are a set, an assertion joins it.
                "modality" if !provider.caps.modalities.contains(&object) => {
                    provider.caps.modalities.push(object);
                }
                _ => {}
            }
        }
        conflicts
    }
}

impl Default for Registry {
    fn default() -> Self {
        Registry::single(OpenAiConfig::ollama("llama3.2"))
    }
}

impl From<OpenAiConfig> for Registry {
    fn from(config: OpenAiConfig) -> Self {
        Registry::single(config)
    }
}

/// Mount the LLM facade, one backend per configured provider, and the config
/// resource.
///
/// Binds `urn:llm:ask` (the facade), a `urn:llm:<provider>:ask` / `:up` /
/// `:installed` / `:model` for every provider in the registry (each directly
/// addressable and catalog-advertised with its own model/base_url), and
/// `urn:llm:config` (the effective registry, keys redacted). A provider declaring
/// `vendor: "ollama"` also gets `urn:llm:<provider>:embed`, and when any does,
/// `urn:llm:embed` is bound beside `urn:llm:ask` (see [`EmbedFacade`]).
/// Accepts a [`Registry`] or — via `From<OpenAiConfig>` — a single [`OpenAiConfig`].
/// The host supplies the [`HttpTransport`]. A provider naming an `api_key_secret`
/// needs a [`SecretReader`] too: mount with [`space_with_secrets`], or set
/// [`OpenAiConfig::secrets`] on the provider.
pub fn space(transport: Arc<dyn HttpTransport>, registry: impl Into<Registry>) -> EndpointSpace {
    build_space(transport, registry.into(), None)
}

/// Mount a host-owned token ceiling over every ask in the registry. Cloning
/// the Arc shares its balance across providers and direct or routed calls.
/// Metered answers are buffered so dropping a stream cannot evade accounting.
/// Configure [`OpenAiConfig::secrets`] on providers that need a secret reader.
pub fn space_with_budget(
    transport: Arc<dyn HttpTransport>,
    registry: impl Into<Registry>,
    budget: Arc<TokenBudget>,
) -> EndpointSpace {
    build_space(transport, registry.into(), Some(budget))
}

fn build_space(
    transport: Arc<dyn HttpTransport>,
    registry: Registry,
    budget: Option<Arc<TokenBudget>>,
) -> EndpointSpace {
    let mut space = EndpointSpace::new()
        .bind(
            Exact::new("urn:llm:ask"),
            AskFacade {
                registry: registry.clone(),
                transport: transport.clone(),
                budget: budget.clone(),
            },
        )
        .bind(
            Exact::new("urn:llm:config"),
            ConfigEndpoint::new(registry.clone()),
        )
        .bind(
            Exact::new("urn:llm:models"),
            ModelsEndpoint::new(registry.clone(), Arc::clone(&transport)),
        )
        .bind(
            Exact::new("urn:llm:select"),
            SelectEndpoint::new(registry.clone(), Arc::clone(&transport)),
        );
    for provider in &registry.providers {
        space = space
            .bind(
                Exact::new(format!("urn:llm:{}:ask", provider.provider)),
                OpenAiBackend {
                    budget: budget.clone(),
                    ..OpenAiBackend::new(provider.clone(), Arc::clone(&transport))
                },
            )
            .bind(
                Exact::new(format!("urn:llm:{}:up", provider.provider)),
                UpEndpoint::new(provider.clone(), Arc::clone(&transport)),
            )
            .bind(
                Exact::new(format!("urn:llm:{}:installed", provider.provider)),
                InstalledEndpoint::new(provider.clone(), Arc::clone(&transport)),
            )
            .bind(
                Exact::new(format!("urn:llm:{}:model", provider.provider)),
                ModelEndpoint::new(provider.clone(), Arc::clone(&transport)),
            );
        if embed::embeds(provider) {
            space = space.bind(
                Exact::new(format!("urn:llm:{}:embed", provider.provider)),
                EmbedBackend::new(provider.clone(), Arc::clone(&transport)),
            );
        }
    }
    if registry.providers.iter().any(embed::embeds) {
        space = space.bind(
            Exact::new("urn:llm:embed"),
            EmbedFacade::new(registry.clone()),
        );
    }
    space
}

/// [`space`], with the host's [`SecretReader`] for the provider keys the registry
/// names by `api_key_secret`. The reader replaces any a provider already carried.
///
/// A keyed provider's actions then require `urn:cap:net:<host>` and its
/// [`use_scope`] (`urn:cap:llm:use:<provider>`), and the key is read through
/// `secrets`, on the host's authority: the caller holds no
/// `urn:cap:secret:read:<name>`, so the grant that lets it ask the model never
/// lets it read the key from `urn:secret:<name>` (ledger #2706).
pub fn space_with_secrets(
    transport: Arc<dyn HttpTransport>,
    secrets: Arc<dyn SecretReader>,
    registry: impl Into<Registry>,
) -> EndpointSpace {
    let mut registry = registry.into();
    for provider in &mut registry.providers {
        provider.secrets = Some(Arc::clone(&secrets));
    }
    space(transport, registry)
}

// ---- the facade -------------------------------------------------------------

/// `urn:llm:ask` — the front grammar. Picks a backend (`provider=` arg, else
/// `needs=` resolved over the trait profiles, else the configured default) and
/// re-issues the request to `urn:llm:<provider>:ask`.
pub struct AskFacade {
    budget: Option<Arc<TokenBudget>>,
    registry: Registry,
    transport: Arc<dyn HttpTransport>,
}

impl AskFacade {
    /// A facade over `registry`: routes by `provider=`, else resolves `needs=`
    /// against the trait profiles (declared ⊕ discovered), else falls back to the
    /// registry's default. The transport is used only for trait discovery.
    pub fn new(registry: Registry, transport: Arc<dyn HttpTransport>) -> Self {
        AskFacade {
            budget: None,
            registry,
            transport,
        }
    }
}

impl AskFacade {
    async fn route(&self, inv: &Invocation<'_>) -> Result<Request> {
        // Explicit `provider=` wins; then `needs=` (capability-based selection);
        // then the configured default.
        // Both routing inputs are read strictly: one supplied in a form this
        // facade cannot read is refused, never treated as absent — absent means
        // "the default", and a policy the facade could not read must not route
        // to it.
        let provider = optional_str(inv, "provider")?;
        let needs = optional_str(inv, "needs")?;
        let provider = if let Some(name) = provider {
            name.to_string()
        } else if let Some(needs) = needs {
            let chat = chat::Chat::read(
                inv,
                requested_face(inv, &TEXT_OR_JSON)? == "application/json",
            )?;
            budget::Plan::read(inv, &chat, self.budget.as_deref())?;
            parse_needs(needs)?;
            let (effective, _) = effective_registry(&self.registry, &self.transport, inv).await;
            let selected = select_reachable(inv, &effective, needs, "urn:llm:ask")?;
            if selected.caps.tools == Some(false) && chat.uses_tools {
                return Err(chat::unsupported(&selected.provider));
            }
            selected.provider.clone()
        } else {
            self.registry.default.clone()
        };
        let target = Iri::parse(format!("urn:llm:{provider}:ask"))
            .map_err(|e| Error::Endpoint(format!("urn:llm:ask: bad provider `{provider}`: {e}")))?;
        let mut req = Request::new(Verb::Source, target);
        req.args = inv.request.args.clone();
        Ok(req)
    }
}

#[async_trait]
impl Endpoint for AskFacade {
    async fn invoke(&self, inv: &Invocation<'_>) -> Result<Representation> {
        inv.issue(self.route(inv).await?).await
    }

    async fn invoke_body(&self, inv: &Invocation<'_>) -> Result<Representation<Body>> {
        inv.issue_body(self.route(inv).await?).await
    }

    fn name(&self) -> &str {
        "llm-ask"
    }

    fn describe(&self) -> Description {
        let description = ask_description(
            "llm-ask",
            "Ask an LLM: route to a backend (provider=, else needs= resolved over the \
             trait profiles, else the configured default) and return the completion.",
        )
        .input(
            ArgSpec::new("provider")
                .summary("backend to route to, e.g. ollama (default: configured)")
                .class(XSD_STRING)
                .optional(),
        )
        .input(
            ArgSpec::new("needs")
                .summary(
                    "capability requirements, e.g. \"vision, ctx>=32k, cost<=cheap\" or \
                     \"batchAt<=10\" when fanning out 10 ways",
                )
                .class(XSD_STRING)
                .optional(),
        );
        // The provider is chosen at invocation time. Declare the parameterized
        // floor here; the routed backend checks the exact provider's use scope.
        if self
            .registry
            .providers
            .iter()
            .any(|p| p.api_key_secret.is_some())
        {
            description.requires("urn:cap:llm:use:*")
        } else {
            description
        }
    }
}

// ---- the OpenAI-compatible backend -----------------------------------------

/// `urn:llm:<provider>:ask` — one OpenAI-compatible chat backend over REST.
pub struct OpenAiBackend {
    budget: Option<Arc<TokenBudget>>,
    /// `llm-<provider>-ask`: one id per bound backend (ledger #2637).
    id: String,
    config: OpenAiConfig,
    transport: Arc<dyn HttpTransport>,
}

impl OpenAiBackend {
    /// A backend for `config`, sending over `transport`.
    pub fn new(config: OpenAiConfig, transport: Arc<dyn HttpTransport>) -> Self {
        OpenAiBackend {
            budget: None,
            id: format!("llm-{}-ask", config.provider),
            config,
            transport,
        }
    }
}

#[async_trait]
impl Endpoint for OpenAiBackend {
    async fn invoke(&self, inv: &Invocation<'_>) -> Result<Representation> {
        // answer(false) only constructs Bytes, after receive's existing HTTP
        // bound. Do not impose a second bound on the normalized JSON envelope.
        Ok(self.answer(inv, false).await?.map_body(|body| match body {
            Body::Bytes(bytes) => bytes.to_vec(),
            _ => unreachable!("a buffered completion cannot return a stream"),
        }))
    }

    async fn invoke_body(&self, inv: &Invocation<'_>) -> Result<Representation<Body>> {
        self.answer(inv, true).await
    }

    fn name(&self) -> &str {
        &self.id
    }

    fn describe(&self) -> Description {
        requires_use(
            ask_description(
                &self.id,
                "Chat completion via an OpenAI-compatible backend (Ollama/vLLM/llama.cpp/mlx_lm/LM Studio).",
            ),
            &self.config,
        )
    }
}

/// `description`, plus the provider's [`use_scope`] when its key lives in
/// ikigai-secret: declared = enforced, on every action that sends the key (ask,
/// up, installed, and a discovering provider's model). A provider with no key or
/// an inline one declares nothing more.
fn requires_use(description: Description, config: &OpenAiConfig) -> Description {
    if config.api_key_secret.is_some() {
        description.requires(use_scope(&config.provider))
    } else {
        description
    }
}

impl OpenAiBackend {
    async fn answer(&self, inv: &Invocation<'_>, streaming: bool) -> Result<Representation<Body>> {
        // Reaching a server — even localhost — is a network act, gated per-host by
        // the same capability convention ikigai-http uses (urn:cap:net:<host>).
        let url = require_net(
            inv,
            &self.config.base_url,
            "chat/completions",
            &format!("urn:llm:{}:ask", self.config.provider),
        )?;

        let face = requested_face(inv, &TEXT_OR_JSON)?;
        let chat = chat::Chat::read(inv, face == "application/json")?;
        if chat.uses_tools && self.config.caps.tools == Some(false) {
            return Err(chat::unsupported(&self.config.provider));
        }
        let plan = budget::Plan::read(inv, &chat, self.budget.as_deref())?;
        let metered = plan.metered();
        let named_model = optional_str(inv, "model")?;
        let temperature = optional_str(inv, "temperature")?
            .map(parse_temperature)
            .transpose()?;
        let streaming = streaming && face != "application/json" && !metered;

        // `model=` wins verbatim — always, for a discovering provider too: the
        // caller named a model, and naming one is never a request to go looking.
        // Otherwise: the configured id, else whatever the server serves now.
        let (model, advertised) = match named_model {
            Some(named) => (named.to_string(), None),
            None => {
                resolve_model(
                    self.transport.as_ref(),
                    inv,
                    &self.config,
                    &format!("urn:llm:{}:ask", self.config.provider),
                )
                .await?
            }
        };
        if chat.uses_tools
            && self.config.caps.tools.is_none()
            && advertised.and_then(|caps| caps.tools) == Some(false)
        {
            return Err(chat::unsupported(&self.config.provider));
        }
        let mut payload = json!({ "model": model, "messages": chat.messages, "stream": streaming });
        if let Some(tools) = &chat.tools {
            payload["tools"] = json!(tools);
        }
        if let Some(t) = temperature {
            payload["temperature"] = json!(t);
        }
        if let Some(m) = plan.max_tokens {
            payload["max_tokens"] = json!(m);
        }

        let headers = provider_headers(inv, &self.config, true).await?;
        let reservation = plan.reserve()?;
        let mut response =
            match post_response(self.transport.as_ref(), &url, &headers, &payload).await {
                Ok(response) => response,
                Err(error) => {
                    if budget::never_connected(&error, &url) {
                        if let Some(hold) = reservation {
                            hold.refund();
                        }
                    }
                    return Err(error);
                }
            };
        let mut answered_by = model;

        // The configured DEFAULT model may not exist on this machine's server
        // (the demo moved hosts, the model was never pulled). A request that
        // names `model=` explicitly errors honestly — never substitute — but a
        // defaulted one resolves against what IS installed and retries once.
        // Each metered ask authorizes only one completion attempt.
        if response.status == 404 && named_model.is_none() && !metered {
            // Smallest model the server SAYS can chat. A substitution the caller
            // did not ask for needs evidence: an embedder may sort first
            // (they're tiny) but can't answer a chat request, and a listing
            // that says nothing about capabilities (the OpenAI-compat
            // `/models`) is not evidence — "unknown passes" is the rule for
            // listing and discovery, never for substituting. No evidence, no
            // retry: the 404 surfaces.
            let fallback = installed_models(self.transport.as_ref(), inv, &self.config)
                .await
                .ok()
                .and_then(|models| {
                    models
                        .into_iter()
                        .find(|m| {
                            m.capabilities.iter().any(|c| c == "completion")
                                && (!chat.uses_tools || model_supports(m, "tools"))
                        })
                        .map(|m| m.model)
                });
            if let Some(first) = fallback {
                if first != answered_by {
                    payload["model"] = json!(first);
                    response =
                        post_response(self.transport.as_ref(), &url, &headers, &payload).await?;
                    answered_by = first;
                }
            }
        }

        // Label this span with what actually answered — the trace says "on which
        // model, at which provider/tier" by name instead of leaving it implicit
        // in the target IRI (a free no-op untraced). Noted once, after the
        // fallback: labeling the model that 404'd named the wrong one.
        inv.trace_note("model", &answered_by);
        inv.trace_note("provider", &self.config.provider);
        if let Some(cost) = &self.config.caps.cost {
            inv.trace_note("cost", cost);
        }

        if response.status >= 400 {
            let response = receive(response).await?;
            if let Some(hold) = reservation {
                hold.failed(response.status, &response.body);
            }
            let detail = match chat.prompt {
                Some(prompt) if chat.tools.is_none() => {
                    let caller_text: Vec<&str> =
                        std::iter::once(prompt).chain(chat.system).collect();
                    error_detail(
                        &response,
                        &caller_text,
                        &provider_credentials(&self.config, &headers),
                    )
                }
                _ => chat::reason(
                    &response,
                    &chat,
                    &answered_by,
                    &provider_credentials(&self.config, &headers),
                    &self.config.base_url,
                ),
            };
            return Err(status_failure(
                inv,
                &response,
                format!("llm backend returned {}: {detail}", response.status),
            ));
        }

        if streaming
            && response
                .header("content-type")
                .is_some_and(|kind| media_type_essence(Some(kind)) == "text/event-stream")
        {
            return Ok(Representation::from_body(
                ReprType::new("text/plain").with_param("charset", "utf-8"),
                crate::streaming::completion(response.body),
            ));
        }
        // A server may ignore stream=true and answer one JSON document. Preserve
        // that compatibility, still using the HTTP collector's existing bound.
        let response = receive(response).await?;
        let parsed: Value = serde_json::from_slice(&response.body)
            .map_err(|e| Error::Endpoint(format!("llm: response was not JSON: {e}")))?;
        let budget::Charge { overrun, estimate } = reservation
            .map(|hold| hold.settle(&parsed["usage"]))
            .unwrap_or_default();
        let choice = &parsed["choices"][0];
        let conversation = chat.prompt.is_none() || chat.tools.is_some();
        let calls = if conversation {
            chat::answer_calls(choice, face == "application/json")?
        } else {
            Vec::new()
        };
        let refusal = choice["message"]["refusal"]
            .as_str()
            .filter(|_| conversation);
        let finish = choice["finish_reason"].as_str();
        let text = match choice["message"].get("content") {
            Some(Value::String(text)) => text.as_str(),
            None | Some(Value::Null) if !calls.is_empty() || refusal.is_some() => "",
            Some(Value::Null) if conversation && finish.is_some_and(|s| !s.is_empty()) => {
                if face != "application/json" {
                    let advice = if finish == Some("length") {
                        "The model stopped at its reply limit before producing any text. \
                         Increase max_tokens and try again."
                    } else {
                        "The model stopped before producing any text. \
                         Use as=application/json to see the finish reason."
                    };
                    return Err(Error::Refused(advice.into()));
                }
                ""
            }
            _ => {
                return Err(Error::Endpoint(
                    "llm: no choices[0].message.content in response".to_string(),
                ))
            }
        };

        // Default: the completion text. `as=application/json`: a normalized
        // envelope. Uncacheable by default (generation is non-deterministic).
        if face == "application/json" {
            let mut envelope = json!({
                "text": text,
                "model": parsed["model"].as_str().unwrap_or(answered_by.as_str()),
                "finish_reason": finish,
                "usage": parsed.get("usage").cloned().unwrap_or(Value::Null),
            });
            if conversation {
                chat::add_fields(&mut envelope, &parsed);
                if let Some(reason) = refusal {
                    envelope["refusal"] = json!(reason);
                }
            }
            if let Some(tokens) = estimate {
                envelope["estimated_charge_tokens"] = json!(tokens);
            }
            if overrun > 0 {
                envelope["over_budget_tokens"] = json!(overrun);
            }
            if !calls.is_empty() {
                envelope["tool_calls"] = json!(calls);
            }
            Ok(Representation::new(
                ReprType::new("application/json").with_param("charset", "utf-8"),
                serde_json::to_vec(&envelope).unwrap_or_default(),
            )
            .into_body())
        } else {
            let text = if text.is_empty() {
                refusal.unwrap_or(text)
            } else {
                text
            };
            Ok(Representation::new(
                ReprType::new("text/plain").with_param("charset", "utf-8"),
                if overrun > 0 {
                    let unit = if overrun == 1 { "token" } else { "tokens" };
                    format!("{text}\n\nThe token limit was exceeded by {overrun} {unit}.")
                        .into_bytes()
                } else {
                    text.as_bytes().to_vec()
                },
            )
            .into_body())
        }
    }
}

/// What an error response contributes to our error text. An error travels
/// through traces, logs and MCP replies, so it carries the server's REASON and
/// nothing else of what the server chose to echo:
///
/// * a JSON body contributes its human-readable fields only — OpenAI's
///   `error.message` (or a bare `error` string), a top-level `message` or
///   `detail` string, or the `msg` of each FastAPI/pydantic `detail[]` entry. A
///   JSON body in none of those shapes contributes its field NAMES, never its
///   values: FastAPI's 422 carries the offending request value (`input`), which
///   is the prompt.
/// * any other body is DESCRIBED, never forwarded: its media type's essence and
///   its length, `unstructured error body (text/html, 162 bytes)`. An nginx
///   error page or a proxy's plain-text refusal is the origin's text, not a
///   reason this module can type (ledger #178); the status code still says
///   what kind of failure it was.
///
/// From a JSON body, `credentials` (what [`provider_credentials`] lists: the
/// provider's own key and URL password) are then cut as `[credential]`, and
/// `caller_text` (the prompt and system prompt) as `[prompt]`, each in its raw and
/// its JSON-escaped spelling, wherever a server echoed it: OpenAI's 401 reads
/// "Incorrect API key provided: <key>", and a proxy may quote the whole
/// `Authorization` value or the request URL (ledger #4020). Credentials go first,
/// so a cut prompt cannot split a key into pieces no longer recognized. A
/// description carries none of the server's text, so there is nothing to cut.
fn error_detail(response: &Reply, caller_text: &[&str], credentials: &[String]) -> String {
    if response.body_unread {
        return format!(
            "unread error body ({}, over {DEFAULT_MAX_RESPONSE_BYTES} bytes or unreadable)",
            media_type_essence(response.header("content-type"))
        );
    }
    let body = &response.body;
    let detail = match serde_json::from_slice::<Value>(body) {
        Ok(v) => structured_reason(&v),
        Err(_) if body.is_empty() => return "empty error body".to_string(),
        Err(_) => {
            return format!(
                "unstructured error body ({}, {} bytes)",
                media_type_essence(response.header("content-type")),
                body.len()
            )
        }
    };
    let detail = credentials
        .iter()
        .fold(detail, |detail, secret| cut(detail, secret, "[credential]"));
    caller_text
        .iter()
        .fold(detail, |detail, text| cut(detail, text, "[prompt]"))
}

/// `detail` with `text`, in its raw and its JSON-escaped spelling, replaced by
/// `mark`. Empty text cuts nothing.
fn cut(detail: String, text: &str, mark: &str) -> String {
    if text.is_empty() {
        return detail;
    }
    let escaped = serde_json::to_string(text).unwrap_or_default();
    let escaped = escaped.trim_matches('"');
    let detail = detail.replace(text, mark);
    if escaped.is_empty() {
        detail
    } else {
        detail.replace(escaped, mark)
    }
}

/// What a provider's error text must never carry: each `Authorization` value in
/// `headers` (the ones [`provider_headers`] built, so a key read through
/// `api_key_secret` is here too) whole and as its bare token, and the userinfo of
/// `config`'s `base_url` whole and as its password. Longest first, so `Bearer
/// <token>` is cut whole before the token inside it.
fn provider_credentials(config: &OpenAiConfig, headers: &[(String, String)]) -> Vec<String> {
    let mut secrets = Vec::new();
    for (name, value) in headers {
        if name.eq_ignore_ascii_case("authorization") {
            secrets.push(value.clone());
            if let Some((_, token)) = ikigai_http::auth::scheme(value) {
                secrets.push(token.to_string());
            }
        }
    }
    if let Some(info) = userinfo(&config.base_url) {
        secrets.push(info.to_string());
        if let Some((_, password)) = info.split_once(':') {
            secrets.push(password.to_string());
        }
    }
    secrets.retain(|s| !s.is_empty());
    secrets.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    secrets.dedup();
    secrets
}

/// The `type/subtype` of a `Content-Type` header, parameters dropped and
/// lowercased — or a fixed phrase when there is none, or when the value is not a
/// media type. The header is the origin's text as much as the body is, so a
/// value that is not two RFC 9110 tokens around one `/` is not echoed.
fn media_type_essence(header: Option<&str>) -> String {
    let Some(value) = header else {
        return "no content type".to_string();
    };
    let essence = value.split(';').next().unwrap_or("").trim();
    let is_token = |part: &str| {
        !part.is_empty()
            && part.len() <= 64
            && part
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b))
    };
    match essence.split_once('/') {
        Some((kind, sub)) if is_token(kind) && is_token(sub) => essence.to_ascii_lowercase(),
        _ => "unrecognized content type".to_string(),
    }
}

/// The reason a JSON error body states, or the names of the fields it has.
fn structured_reason(v: &Value) -> String {
    if let Some(m) = v["error"]["message"]
        .as_str()
        .or_else(|| v["error"].as_str())
    {
        return m.to_string();
    }
    for field in ["message", "detail"] {
        if let Some(m) = v[field].as_str() {
            return m.to_string();
        }
    }
    if let Some(entries) = v["detail"].as_array() {
        let msgs: Vec<&str> = entries.iter().filter_map(|e| e["msg"].as_str()).collect();
        if !msgs.is_empty() {
            return msgs.join("; ");
        }
    }
    match v.as_object() {
        Some(fields) => format!(
            "unrecognized error body (fields: {})",
            fields
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        None => "unrecognized error body".to_string(),
    }
}

/// An optional inline argument: `None` when the caller did not supply it, an
/// error when it was supplied in a form this endpoint cannot read (a reference,
/// interned content, bytes that are not UTF-8). Testing `if let Ok(..) =
/// inv.inline_str(..)` conflates the two, and for a routing input that fails
/// OPEN: a `needs=vendor!=openai` carried by reference was dropped and the ask
/// went to the default, which was OpenAI.
fn optional_str<'i>(inv: &'i Invocation<'_>, name: &str) -> Result<Option<&'i str>> {
    match inv.inline_str(name) {
        Ok(value) => Ok(Some(value)),
        Err(Error::MissingArgument(_)) => Ok(None),
        Err(other) => Err(other),
    }
}

/// The faces an endpoint serves through `as=`, DEFAULT FIRST. One list feeds
/// both the `as` ArgSpec's `one_of` (what the manifold and
/// `urn:kernel:validate` hold a call to) and [`requested_face`] (what the code
/// serves), so the two cannot drift apart again (ledger #179).
const TEXT_OR_JSON: [&str; 2] = ["text/plain", "application/json"];
/// See [`TEXT_OR_JSON`]: `urn:llm:models`, whose default is the JSON inventory.
const JSON_OR_TURTLE: [&str; 2] = ["application/json", "text/turtle"];

/// The face a caller asked for with `as=`, matched against the declared `faces`
/// by the media type's ESSENCE: parameters dropped and case folded (RFC 9110
/// section 8.3.1), so `application/json; charset=utf-8` is `application/json`.
/// Absent means `faces[0]`, the declared default. Anything else is refused,
/// as the manifold refuses it: `contains("json")` used to serve JSON for
/// `application/ld+json` and the default for a face never declared.
fn requested_face(inv: &Invocation<'_>, faces: &[&'static str]) -> Result<&'static str> {
    let Some(asked) = optional_str(inv, "as")? else {
        return Ok(faces[0]);
    };
    let essence = asked
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    faces
        .iter()
        .copied()
        .find(|face| *face == essence)
        .ok_or_else(|| Error::InvalidArgument {
            name: "as".to_string(),
            detail: format!(
                "not a face this endpoint serves; one of: {} (parameters such as \
                 charset are ignored)",
                faces.join(", ")
            ),
        })
}

/// `temperature`, declared `xsd:double`: a finite number or a refusal. A value
/// that does not parse used to be dropped (the request went without one), and a
/// non-finite one was sent as JSON `null`, which JSON cannot represent otherwise.
fn parse_temperature(s: &str) -> Result<f64> {
    s.trim()
        .parse::<f64>()
        .ok()
        .filter(|t| t.is_finite())
        .ok_or_else(|| Error::InvalidArgument {
            name: "temperature".to_string(),
            detail: format!("expected a finite number, got `{s}`"),
        })
}

/// `max_tokens`, declared `xsd:positiveInteger`: 1 or more, or a refusal.
fn parse_max_tokens(s: &str) -> Result<u64> {
    s.trim()
        .parse::<u64>()
        .ok()
        .filter(|n| *n >= 1)
        .ok_or_else(|| Error::InvalidArgument {
            name: "max_tokens".to_string(),
            detail: format!("expected a positive integer, got `{s}`"),
        })
}

/// The shared parameter contract for the facade and the backends.
fn ask_description(id: &str, summary: &str) -> Description {
    let description = Description::new(id)
        .summary(summary)
        .verb(Verb::Source)
        .group(InputGroup::exactly_one(["prompt", "messages"]).pipe("prompt"))
        .input(
            ArgSpec::new("prompt")
                .summary("supply prompt, piped content or messages")
                .class(XSD_STRING)
                .optional(),
        )
        .input(
            ArgSpec::new("messages")
                .summary("JSON array of chat messages instead of prompt and system")
                .class(XSD_STRING)
                .optional(),
        )
        .input(
            ArgSpec::new("tools")
                .summary(
                    "JSON array of function definitions. Use as=application/json for tool calls.",
                )
                .class(XSD_STRING)
                .optional(),
        )
        .input(
            ArgSpec::new("token_limit")
                .summary("per-call input plus output token ceiling, bounded by the host budget")
                .class(XSD_NON_NEGATIVE_INTEGER)
                .optional(),
        )
        .input(
            ArgSpec::new("model")
                .summary("model name (default: the backend's)")
                .class(XSD_STRING)
                .optional(),
        )
        .input(
            ArgSpec::new("system")
                .summary("system prompt")
                .class(XSD_STRING)
                .optional(),
        )
        .input(
            ArgSpec::new("temperature")
                .summary("sampling temperature")
                .class(XSD_DOUBLE)
                .optional(),
        )
        .input(
            ArgSpec::new("max_tokens")
                .summary("maximum tokens to generate")
                .class(XSD_POSITIVE_INTEGER)
                .optional(),
        )
        .input(
            ArgSpec::new("as")
                .summary("application/json for text, model, finish reason, usage and any tool calls. Default text/plain.")
                .class(XSD_STRING)
                .one_of(TEXT_OR_JSON)
                .default_value(TEXT_OR_JSON[0])
                .optional(),
        )
        .output("text/plain;charset=utf-8")
        .output("application/json;charset=utf-8")
        .requires(CAP_NET);
    fails_like_an_origin(description)
}

/// The failure classes an action that asks a provider over HTTP can produce, declared
/// (core 0.1.108's `Description::fails`, ledger #1546) so a caller or an agent plans its
/// retries from the contract: every class ikigai-http's status table and transport
/// table can return besides the implied ones, `permanent` (a 404, a 409, a 501, a bad
/// argument) and `denied` (beside the declared `urn:cap:net:*`).
///
/// - `transient`: no answer (a refused connection, a DNS failure, a timeout), a 502, a
///   503 without a delay, a 408 or 504, or a completion stream ending before `[DONE]`;
/// - `retry-after`: a 429, or a 503 carrying `Retry-After`;
/// - `over-budget`: a 413, 414 or 431 (the prompt was too large for the server), a
///   token estimate above the available allowance, a buffered answer over
///   [`DEFAULT_MAX_RESPONSE_BYTES`] (see [`receive`]), a live
///   event over its framing limit, collection past the run's byte pool, or a live
///   body past its run's deadline;
/// - `refused`: a 401 or 403 (the server refused the configured key), or a refusal delta;
/// - `unknown`: a 500 or other 5xx, malformed JSON/SSE, a non-text delta, or an
///   in-band streaming error. Provider text is never quoted from streaming errors.
const ORIGIN_FAILURES: [FailureClass; 5] = [
    FailureClass::Transient,
    FailureClass::RetryAfter,
    FailureClass::OverBudget,
    FailureClass::Refused,
    FailureClass::Unknown,
];

/// `description` declaring [`ORIGIN_FAILURES`].
fn fails_like_an_origin(description: Description) -> Description {
    ORIGIN_FAILURES
        .into_iter()
        .fold(description, Description::fails)
}

// ---- the config resource ----------------------------------------------------

/// `urn:llm:config` — reports the effective registry (default + configured
/// providers), with API keys **redacted** and any `user:password@` removed from
/// a `base_url`. Secret-store names are redacted too: this resource is public.
pub struct ConfigEndpoint {
    registry: Registry,
}

impl ConfigEndpoint {
    fn new(registry: Registry) -> Self {
        ConfigEndpoint { registry }
    }
}

#[async_trait]
impl Endpoint for ConfigEndpoint {
    async fn invoke(&self, _inv: &Invocation<'_>) -> Result<Representation> {
        let mut providers = serde_json::Map::new();
        for p in &self.registry.providers {
            providers.insert(
                p.provider.clone(),
                json!({
                    // Userinfo removed: a proxy's `user:pass@` is a secret like
                    // the key below, and this resource requires no capability.
                    "base_url": redacted_url(&p.base_url),
                    // `null` for a provider that names the server: nothing is
                    // configured. This resource reports the REGISTRY, so it
                    // stays a pure config read — it never probes.
                    "model": p.default_model,
                    "api_key": p.api_key.as_ref().map(|_| "***"),
                    // This resource is public; do not expose the host's
                    // secret-store names, even to a caller allowed to use a key.
                    "api_key_secret": p.api_key_secret.as_ref().map(|_| "***"),
                }),
            );
        }
        let out = json!({ "default": self.registry.default, "providers": providers });
        Ok(Representation::new(
            ReprType::new("application/json").with_param("charset", "utf-8"),
            serde_json::to_vec(&out).unwrap_or_default(),
        )
        .cacheable()
        .depends_on(CONFIG_THREAD))
    }

    fn name(&self) -> &str {
        "llm-config"
    }

    fn describe(&self) -> Description {
        Description::new("llm-config")
            .summary(
                "The effective LLM provider registry (default + configured backends; \
                 API keys, secret names, and URL credentials redacted).",
            )
            .verb(Verb::Source)
            .verb(Verb::Meta)
            .output("application/json")
            // A config read: it cannot fail but for a malformed request.
            .fails(FailureClass::Permanent)
    }
}

// ---- the model-identity resource --------------------------------------------

/// `urn:llm:<provider>:model` — the provider's configured model id, verbatim,
/// as `text/plain`. The cheap identity face: one small resolve answers "which
/// model actually serves this provider?" for consumers that fold TRUE model
/// identity into derived artifacts (archive version tags, provenance labels)
/// without coupling to the whole `urn:llm:config` registry JSON. Model ids are
/// not secrets (unlike the api keys `:config` redacts) — nothing is hidden.
///
/// **Two cost contracts, chosen by the provider's own config** — the resource is
/// the same, the provider decides what it costs:
///
/// * A provider that **pinned a model** answers from config: no network, no
///   capability, permanently cacheable, on the same grounds as `urn:llm:config`
///   and `urn:llm:models` (the host loads the registry at start-up, so a config
///   edit needs a restart, which also empties the cache — live reload does not
///   exist yet; if it lands, `:config`, `:models`, and `:model` all need the
///   same golden-thread cut).
/// * A provider that **names only the server** has no configured id to report,
///   so the discovered id is the only honest answer: it probes the backend
///   (`urn:cap:net:*`, declared) and is **uncacheable** — caching it would
///   reintroduce exactly the staleness discovery removes, and a cached
///   representation cannot be invalidated across a mount.
///
/// For [`ikigai-browse`]'s explain archive — which keys version tags on this
/// resource — that is the semantics it already asks for: the four pinned
/// providers keep their exact id (no archive re-derivation), and a discovering
/// provider re-keys when the model behind the server actually changes, which is
/// the stated feature ("a model swap re-keys the archive without any
/// browse-side config").
///
/// [`ikigai-browse`]: https://github.com/ikigai-rs/ikigai-browse
pub struct ModelEndpoint {
    /// `llm-<provider>-model`: one id per bound backend (ledger #2637).
    id: String,
    config: OpenAiConfig,
    transport: Arc<dyn HttpTransport>,
}

impl ModelEndpoint {
    fn new(config: OpenAiConfig, transport: Arc<dyn HttpTransport>) -> Self {
        ModelEndpoint {
            id: format!("llm-{}-model", config.provider),
            config,
            transport,
        }
    }
}

#[async_trait]
impl Endpoint for ModelEndpoint {
    async fn invoke(&self, inv: &Invocation<'_>) -> Result<Representation> {
        fn plain(model: String) -> Representation {
            Representation::new(
                ReprType::new("text/plain").with_param("charset", "utf-8"),
                model.into_bytes(),
            )
        }
        match &self.config.default_model {
            Some(model) => Ok(plain(model.clone()).cacheable().depends_on(CONFIG_THREAD)),
            None => {
                let (model, _) = resolve_model(
                    self.transport.as_ref(),
                    inv,
                    &self.config,
                    &format!("urn:llm:{}:model", self.config.provider),
                )
                .await?;
                Ok(plain(model)) // live fact: uncacheable
            }
        }
    }

    fn name(&self) -> &str {
        &self.id
    }

    fn describe(&self) -> Description {
        let description = Description::new(&self.id)
            .verb(Verb::Source)
            .verb(Verb::Meta)
            .output("text/plain;charset=utf-8");
        // Declared = enforced: only the discovering form touches the network, so
        // only it declares the net capability (declaring it on the config read
        // would make the manifold over-offer).
        if self.config.default_model.is_some() {
            // A config read: it cannot fail but for a malformed request.
            description.fails(FailureClass::Permanent).summary(
                "The provider's configured model id, verbatim (text/plain) — the cheap \
                 identity face for consumers folding true model identity into derived \
                 artifacts (archive version tags, provenance labels) without pulling \
                 the whole urn:llm:config registry. No network; cacheable.",
            )
        } else {
            fails_like_an_origin(requires_use(
                description
                    .summary(
                        "The model this provider's SERVER is serving right now (text/plain) \
                         — this provider pinned no model, so the discovered id is the only \
                         honest identity. Probes the backend; uncacheable.",
                    )
                    .requires(CAP_NET),
                &self.config,
            ))
        }
    }
}

// ---- the model inventory ------------------------------------------------------

/// `urn:llm:models` — the annotated inventory: every configured backend with its
/// model and declared [`Caps`], as JSON (default) or Turtle (`as=text/turtle`).
/// The Turtle face is the queryable trait graph — SPARQL over it is how
/// capability-based selection ("a vision model with ≥32k context") will resolve.
/// Cacheable until the registry changes (a restart, for now) when it is
/// config-derived; a live fact, uncacheable, when building it asked a server —
/// see the private
/// `effective_registry`.
pub struct ModelsEndpoint {
    registry: Registry,
    transport: Arc<dyn HttpTransport>,
}

impl ModelsEndpoint {
    fn new(registry: Registry, transport: Arc<dyn HttpTransport>) -> Self {
        ModelsEndpoint {
            registry,
            transport,
        }
    }

    fn as_json(registry: &Registry) -> Value {
        let mut models = serde_json::Map::new();
        for p in &registry.providers {
            let caps = &p.caps;
            models.insert(
                p.provider.clone(),
                json!({
                    "backend": format!("urn:llm:{}:ask", p.provider),
                    "model": p.default_model,
                    "base_url": redacted_url(&p.base_url),
                    "caps": {
                        "context": caps.context,
                        "modalities": caps.modalities,
                        "tools": caps.tools,
                        "json": caps.json,
                        "cost": caps.cost,
                        "vendor": caps.vendor,
                        "params": caps.params,
                        "batchAt": caps.batch_at,
                    },
                }),
            );
        }
        json!({ "default": registry.default, "models": models })
    }

    /// The trait graph. Every term is `ikigai-vocab`'s (`ik:LlmBackend`,
    /// `ik:model`, `ik:context`, `ik:modality`, `ik:tools`, `ik:jsonMode`,
    /// `ik:cost`, `ik:params`, `ik:batchAt`) — `ik:batchAt` was the last
    /// holdout and landed in 0.1.69. `tests/conformance.rs` walks the whole
    /// graph against the published vocabulary and fails on any term it does
    /// not define, so this list cannot drift silently.
    ///
    /// Datatypes follow the declared `rdfs:range`, because the JSON-LD context
    /// is GENERATED from it: a bare Turtle integer is `xsd:integer`, and
    /// `ik:batchAt` ranges over `xsd:positiveInteger`, so it is tagged by hand.
    /// Value-equal is not term-equal — an untagged one makes `urn:rdf:diff`
    /// between this face and the JSON-LD one report a difference that is not
    /// real. `ik:context` (`xsd:integer`) and the two booleans already agree
    /// with Turtle's shorthand and stay bare.
    fn as_turtle(registry: &Registry) -> String {
        // `xsd:` is declared unconditionally (an unused prefix is legal
        // Turtle) rather than only when a load shape is present: a header that
        // varies with the data is a second thing to get wrong.
        let mut ttl = String::from(
            "@prefix ik: <https://ikigai-rs.dev/ns#> .\n\
             @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n",
        );
        for p in &registry.providers {
            let mut props = vec!["a ik:LlmBackend".to_string()];
            // Absent when a discovering provider's backend could not be reached:
            // the inventory still lists it, rather than failing the whole graph.
            if let Some(model) = &p.default_model {
                props.push(format!("ik:model {}", ttl_str(model)));
            }
            if let Some(c) = p.caps.context {
                props.push(format!("ik:context {c}"));
            }
            for m in &p.caps.modalities {
                props.push(format!("ik:modality {}", ttl_str(m)));
            }
            if let Some(t) = p.caps.tools {
                props.push(format!("ik:tools {t}"));
            }
            if let Some(j) = p.caps.json {
                props.push(format!("ik:jsonMode {j}"));
            }
            if let Some(c) = &p.caps.cost {
                props.push(format!("ik:cost {}", ttl_str(c)));
            }
            if let Some(v) = &p.caps.vendor {
                props.push(format!("ik:vendor {}", ttl_str(v)));
            }
            if let Some(pr) = &p.caps.params {
                props.push(format!("ik:params {}", ttl_str(pr)));
            }
            if let Some(b) = p.caps.batch_at {
                // Tagged, not bare: bare would be `xsd:integer`, the range is
                // `xsd:positiveInteger` — see the datatype note above.
                props.push(format!("ik:batchAt \"{b}\"^^xsd:positiveInteger"));
            }
            ttl.push_str(&format!(
                "\n<urn:llm:{}:ask> {} .\n",
                p.provider,
                props.join(" ;\n    ")
            ));
        }
        ttl.push_str(&format!(
            "\n<urn:llm:ask> ik:routesTo <urn:llm:{}:ask> .\n",
            registry.default
        ));
        ttl
    }
}

/// A Turtle string literal (quote-and-escape). `STRING_LITERAL_QUOTE` excludes
/// exactly four characters — `"`, `\`, LF and CR — and every one is escaped:
/// a discovering provider's model id and modality come from the SERVER, so a
/// line break in one must not make the trait graph unparseable.
fn ttl_str(s: &str) -> String {
    format!(
        "\"{}\"",
        s.replace('\\', "\\\\")
            .replace('"', "\\\"")
            .replace('\n', "\\n")
            .replace('\r', "\\r")
    )
}

#[async_trait]
impl Endpoint for ModelsEndpoint {
    async fn invoke(&self, inv: &Invocation<'_>) -> Result<Representation> {
        // The inventory is declared ⊕ discovered — gaps filled live from the
        // provider (Ollama /api/show) where declared vendor + capability allow.
        // The face is read first: an undeclared one costs no probe.
        let face = requested_face(inv, &JSON_OR_TURTLE)?;
        let (effective, probed) = effective_registry(&self.registry, &self.transport, inv).await;
        let (media, bytes) = if face == "text/turtle" {
            ("text/turtle", Self::as_turtle(&effective).into_bytes())
        } else {
            (
                "application/json",
                serde_json::to_vec(&Self::as_json(&effective)).unwrap_or_default(),
            )
        };
        Ok(with_cacheability(
            Representation::new(ReprType::new(media).with_param("charset", "utf-8"), bytes),
            probed,
        ))
    }

    fn name(&self) -> &str {
        "llm-models"
    }

    fn describe(&self) -> Description {
        Description::new("llm-models")
            .summary(
                "The annotated model inventory: every configured backend with its model \
                 and declared capability profile (context, modalities, tools, cost). \
                 JSON by default; `as=text/turtle` renders the queryable trait graph. \
                 Needs no capability: where the caller's net grant reaches a backend \
                 that offers discovery, gaps are filled live from it; otherwise the \
                 declared profile stands.",
            )
            .verb(Verb::Source)
            .verb(Verb::Meta)
            .input(
                ArgSpec::new("as")
                    .summary("output representation: application/json (default) or text/turtle")
                    .class(XSD_STRING)
                    .one_of(JSON_OR_TURTLE)
                    .default_value(JSON_OR_TURTLE[0])
                    .optional(),
            )
            .output("application/json;charset=utf-8")
            .output("text/turtle;charset=utf-8")
            // Discovery is best-effort (a provider that does not answer keeps its
            // declared profile), so only a malformed request fails.
            .fails(FailureClass::Permanent)
    }
}

// ---- trait discovery (Ollama /api/show) --------------------------------------

/// Traits discovered from Ollama's native `/api/show`: context length (from
/// `model_info.*.context_length`), modalities and tool support (from
/// `capabilities`), and the parameter size. Only attempted for providers that
/// **declare** `vendor: "ollama"` — that declaration is the opt-in that the
/// native API exists; we never probe an unknown vendor with a model name. Only
/// where the capability allows the host; graceful on any failure (None).
async fn discovered_caps(
    transport: &dyn HttpTransport,
    inv: &Invocation<'_>,
    provider: &OpenAiConfig,
) -> Option<Caps> {
    if provider.caps.vendor.as_deref() != Some("ollama") {
        return None;
    }
    // The native API lives at the server root, not under the OpenAI-compat /v1.
    let root = provider
        .base_url
        .trim_end_matches('/')
        .trim_end_matches("/v1");
    let url = format!("{root}/api/show");
    let parsed = url::Url::parse(&url).ok()?;
    if !may_reach(inv, &parsed) {
        return None; // no capability -> no discovery; declared profile stands
    }
    // Needs a model to ask ABOUT. `effective_registry` resolves a discovering
    // provider's model first, so by here it is known — unless the backend was
    // unreachable, in which case there is nothing to show.
    let model = provider.default_model.as_deref()?;
    let body = serde_json::to_vec(&json!({ "model": model })).ok()?;
    let response = transport
        .send(HttpRequest {
            method: Method::Post,
            url,
            headers: provider_headers(inv, provider, true).await.ok()?,
            body,
        })
        .await
        .ok()?;
    if response.status >= 400 {
        return None;
    }
    let response = receive(response).await.ok()?;
    let v: Value = serde_json::from_slice(&response.body).ok()?;
    let mut caps = Caps::default();
    if let Some(info) = v["model_info"].as_object() {
        caps.context = info
            .iter()
            .find(|(k, _)| k.ends_with(".context_length"))
            .and_then(|(_, val)| val.as_u64());
    }
    if let Some(list) = v["capabilities"].as_array() {
        let has = |name: &str| list.iter().any(|c| c.as_str() == Some(name));
        caps.modalities = if has("vision") {
            vec!["text".to_string(), "vision".to_string()]
        } else {
            vec!["text".to_string()]
        };
        caps.tools = Some(has("tools"));
    }
    caps.params = v["details"]["parameter_size"]
        .as_str()
        .map(|s| s.to_string());
    Some(caps)
}

/// Declared ⊕ discovered, **declared-wins**: discovery only fills gaps. (The
/// annotation layer sits ABOVE declared and may override — the precedence
/// ladder is annotations > declared > discovered.)
fn merge_declared_wins(declared: &Caps, discovered: Caps) -> Caps {
    Caps {
        context: declared.context.or(discovered.context),
        // A SET, so "fill gaps" is a union: discovery adds a modality the
        // declaration did not list, and the declaration (or an annotation, which
        // lands here) adds one the server under-reports. Taking the declared list
        // wholesale whenever it was non-empty meant one annotated `vision`
        // erased every discovered modality, `text` included.
        modalities: {
            let mut all = declared.modalities.clone();
            for m in discovered.modalities {
                if !all.contains(&m) {
                    all.push(m);
                }
            }
            all
        },
        tools: declared.tools.or(discovered.tools),
        json: declared.json.or(discovered.json),
        cost: declared.cost.clone().or(discovered.cost),
        vendor: declared.vendor.clone().or(discovered.vendor),
        params: declared.params.clone().or(discovered.params),
        // NOT `.or(discovered.batch_at)`, and structurally so: nothing
        // discovers a load shape (no listing advertises it), and a server that
        // could assert its own scheduling advantage could talk its way into
        // every fan-out. Declared or unknown — there is no third source.
        batch_at: declared.batch_at,
    }
}

/// This invocation's view of the registry: every provider's declared profile
/// with discovered gaps filled. What `urn:llm:models` reports and selection
/// reasons over.
///
/// The second half of the answer says whether building it **asked a server
/// anything** — a model listing for a provider that names only its server, or
/// Ollama's `/api/show` for a declared `vendor: "ollama"` — whether or not the
/// server answered. Either way the result is then a live fact (a probe that
/// FAILED is the sharpest case: an outage's answer must not outlive the
/// outage). Recorded at the transport, so a new discovery route cannot forget
/// to say so; a probe the capability gate refused never reached it and leaves
/// the result a function of config and capability alone.
async fn effective_registry(
    registry: &Registry,
    transport: &Arc<dyn HttpTransport>,
    inv: &Invocation<'_>,
) -> (Registry, bool) {
    let probing = Probing {
        inner: transport.as_ref(),
        sent: AtomicBool::new(false),
    };
    let transport: &dyn HttpTransport = &probing;
    let mut effective = registry.clone();
    for provider in &mut effective.providers {
        // A provider that named only the SERVER: ask the server what it serves.
        // The same round trip carries that model's advertised capability facts,
        // so discovery costs one request, not two. Deliberately GRACEFUL here —
        // an unreachable backend leaves this entry's model unresolved and the
        // inventory still describes every other provider. `:ask` and `:model`
        // are where an unreachable backend fails loudly, and they must.
        if provider.default_model.is_none() {
            if let Ok((model, advertised)) =
                resolve_model(transport, inv, provider, "urn:llm:models").await
            {
                provider.default_model = Some(model);
                if let Some(found) = advertised {
                    provider.caps = merge_declared_wins(&provider.caps, found);
                }
            }
        }
        if let Some(found) = discovered_caps(transport, inv, provider).await {
            provider.caps = merge_declared_wins(&provider.caps, found);
        }
    }
    (effective, probing.sent.load(Ordering::Relaxed))
}

/// A transport that remembers whether anything went through it.
struct Probing<'a> {
    inner: &'a dyn HttpTransport,
    sent: AtomicBool,
}

#[async_trait]
impl HttpTransport for Probing<'_> {
    async fn send(&self, request: HttpRequest) -> std::result::Result<HttpResponse, String> {
        self.sent.store(true, Ordering::Relaxed);
        self.inner.send(request).await
    }
}

/// Mark a config-derived representation cacheable, under the registry's thread
/// — unless a server was asked for any part of it. A live fact cached would
/// restore exactly the staleness discovery exists to remove: a selection taken
/// while Ollama was down would be served until restart, and a copy cached on
/// the far side of a mount could never be invalidated at all. Nothing cuts a
/// thread when a server's answer changes, so there is no thread to hang it on.
fn with_cacheability(repr: Representation, probed: bool) -> Representation {
    if probed {
        repr
    } else {
        repr.cacheable().depends_on(CONFIG_THREAD)
    }
}

// ---- capability-based selection -------------------------------------------------

/// One parsed requirement from a `needs=` expression.
#[derive(Debug, PartialEq)]
enum Need {
    /// `ctx>=32k` / `context>=32000` — context window at least this many tokens.
    ContextAtLeast(u64),
    /// `cost<=cheap` — cost tier at most this rank (local < cheap < premium).
    CostAtMost(u8),
    /// `cost=local` — exactly this cost tier.
    CostExactly(u8),
    /// `vision` / `modality=vision` — the modality must be declared.
    Modality(String),
    /// `tools` — declared tool/function calling.
    Tools,
    /// `json` — declared structured-output mode.
    Json,
    /// `vendor=ollama` — the declared vendor must be exactly this.
    VendorIs(String),
    /// `vendor!=openai` — governance exclusion: the declared vendor must differ.
    /// A provider that declared NO vendor fails this (it might be that vendor).
    VendorNot(String),
    /// `provider=fast` — this registry entry by name.
    ProviderIs(String),
    /// `provider!=posh` — any registry entry but this one.
    ProviderNot(String),
    /// `batchAt<=10` — *"I am fanning out 10 ways"*: the backend's declared
    /// batching threshold must be at or below that width, i.e. at this width the
    /// backend is inside its throughput regime. It reads the way `cost<=cheap`
    /// does — an upper bound on the DECLARED value — and an undeclared threshold
    /// fails it, because silence is not a claim to batch.
    BatchAtMost(u32),
}

/// The cost-tier ordering selection reasons over.
fn cost_rank(tier: &str) -> Option<u8> {
    match tier {
        "local" => Some(0),
        "cheap" => Some(1),
        "premium" => Some(2),
        _ => None,
    }
}

/// A token count, allowing a `k` suffix (`32k` = 32 × 1024). A count that does
/// not fit in 64 bits is `None` — a grammar error — never a wrapped number: an
/// unchecked multiply panicked in a debug build and, in release, turned a
/// requirement no backend meets into one a 128k backend does.
fn parse_tokens(v: &str) -> Option<u64> {
    let v = v.trim();
    if let Some(n) = v.strip_suffix(['k', 'K']) {
        n.trim().parse::<u64>().ok()?.checked_mul(1024)
    } else {
        v.parse::<u64>().ok()
    }
}

/// Parse a comma-separated `needs=` expression: `trait`, `trait=v`, `trait>=v`,
/// `trait<=v`. Unknown terms are an error — a mistyped requirement must not
/// silently select the wrong model.
fn parse_needs(expr: &str) -> Result<Vec<Need>> {
    let bad = |term: &str, why: &str| Error::InvalidArgument {
        name: "needs".to_string(),
        detail: format!("`{term}`: {why}"),
    };
    let mut needs = Vec::new();
    for term in expr.split(',') {
        let term = term.trim();
        if term.is_empty() {
            continue;
        }
        let need = if let Some((k, v)) = term.split_once(">=") {
            match k.trim() {
                "ctx" | "context" => Need::ContextAtLeast(
                    parse_tokens(v).ok_or_else(|| bad(term, "expected a token count"))?,
                ),
                other => return Err(bad(term, &format!("`{other}` does not support >="))),
            }
        } else if let Some((k, v)) = term.split_once("<=") {
            match k.trim() {
                "cost" => Need::CostAtMost(
                    cost_rank(v.trim()).ok_or_else(|| bad(term, "expected local|cheap|premium"))?,
                ),
                // The operating point, not a capacity: the number on the right
                // is the caller's own fan-out width, and the bound is on the
                // provider's declared crossover.
                "batchAt" | "batch_at" => Need::BatchAtMost(
                    v.trim()
                        .parse::<u32>()
                        .ok()
                        .filter(|n| *n >= 1)
                        .ok_or_else(|| bad(term, "expected a concurrency of 1 or more"))?,
                ),
                other => return Err(bad(term, &format!("`{other}` does not support <="))),
            }
        } else if let Some((k, v)) = term.split_once("!=") {
            match k.trim() {
                "vendor" => Need::VendorNot(v.trim().to_string()),
                "provider" => Need::ProviderNot(v.trim().to_string()),
                other => return Err(bad(term, &format!("`{other}` does not support !="))),
            }
        } else if let Some((k, v)) = term.split_once('=') {
            match k.trim() {
                "cost" => Need::CostExactly(
                    cost_rank(v.trim()).ok_or_else(|| bad(term, "expected local|cheap|premium"))?,
                ),
                "modality" => Need::Modality(v.trim().to_string()),
                "vendor" => Need::VendorIs(v.trim().to_string()),
                "provider" => Need::ProviderIs(v.trim().to_string()),
                other => return Err(bad(term, &format!("unknown trait `{other}`"))),
            }
        } else {
            match term {
                "tools" => Need::Tools,
                "json" => Need::Json,
                "text" | "vision" | "audio" => Need::Modality(term.to_string()),
                other => return Err(bad(term, &format!("unknown requirement `{other}`"))),
            }
        };
        needs.push(need);
    }
    Ok(needs)
}

/// Does a provider satisfy every need? Conservative: a trait it didn't declare
/// cannot satisfy a requirement on it — including a `vendor!=` exclusion, which
/// an undeclared vendor FAILS (it might be the excluded vendor).
fn satisfies(provider: &OpenAiConfig, needs: &[Need]) -> bool {
    let caps = &provider.caps;
    needs.iter().all(|need| match need {
        Need::ContextAtLeast(n) => caps.context.is_some_and(|c| c >= *n),
        Need::CostAtMost(r) => caps
            .cost
            .as_deref()
            .and_then(cost_rank)
            .is_some_and(|c| c <= *r),
        Need::CostExactly(r) => caps.cost.as_deref().and_then(cost_rank) == Some(*r),
        Need::Modality(m) => caps.modalities.iter().any(|x| x == m),
        Need::Tools => caps.tools == Some(true),
        Need::Json => caps.json == Some(true),
        Need::VendorIs(v) => caps.vendor.as_deref() == Some(v.as_str()),
        Need::VendorNot(v) => caps.vendor.as_deref().is_some_and(|x| x != v),
        Need::ProviderIs(n) => provider.provider == *n,
        Need::ProviderNot(n) => provider.provider != *n,
        Need::BatchAtMost(n) => caps.batch_at.is_some_and(|b| b <= *n),
    })
}

/// The satisfying provider under the policy **cheapest-that-fits → smallest
/// context → registry order** (an undeclared cost tier sorts last), among those
/// `admit` lets through.
fn select<'a>(
    registry: &'a Registry,
    needs: &[Need],
    admit: impl Fn(&OpenAiConfig) -> bool,
) -> Option<&'a OpenAiConfig> {
    registry
        .providers
        .iter()
        .enumerate()
        .filter(|(_, p)| satisfies(p, needs) && admit(p))
        .min_by_key(|(i, p)| {
            (
                p.caps.cost.as_deref().and_then(cost_rank).unwrap_or(3),
                p.caps.context.unwrap_or(u64::MAX),
                *i,
            )
        })
        .map(|(_, p)| p)
}

/// Selection as a caller sees it: the winner among the backends **this
/// invocation's capability can reach** — a backend it could not ask is not an
/// answer, and reporting one would hand a caller the identity (IRI, model,
/// vendor) of a backend its grant withholds. When something satisfies `needs`
/// but nothing reachable does, that is an authorization failure, typed
/// [`Error::Denied`], and it names no backend; when nothing satisfies at all,
/// it is the ordinary no-match.
fn select_reachable<'a>(
    inv: &Invocation<'_>,
    registry: &'a Registry,
    needs_text: &str,
    who: &str,
) -> Result<&'a OpenAiConfig> {
    let needs = parse_needs(needs_text)?;
    if let Some(winner) = select(registry, &needs, |p| reachable(inv, p)) {
        return Ok(winner);
    }
    if select(registry, &needs, |_| true).is_some() {
        return Err(Error::Denied(
            format!(
                "{who}: no backend this capability may reach satisfies `{needs_text}` \
             (a urn:cap:net grant for the backend's host is the fix)"
            )
            .into(),
        ));
    }
    Err(no_match_error(who, needs_text, registry))
}

/// May this invocation ask `provider`? The chat route, judged by the same gate
/// the backend itself applies before it sends.
fn reachable(inv: &Invocation<'_>, provider: &OpenAiConfig) -> bool {
    let url = format!(
        "{}/chat/completions",
        provider.base_url.trim_end_matches('/')
    );
    url::Url::parse(&url).is_ok_and(|parsed| may_reach(inv, &parsed))
}

/// A no-match error that says what was asked and what was available.
fn no_match_error(who: &str, needs: &str, registry: &Registry) -> Error {
    let available: Vec<&str> = registry
        .providers
        .iter()
        .map(|p| p.provider.as_str())
        .collect();
    Error::Endpoint(format!(
        "{who}: no configured backend satisfies `{needs}` (providers: {}) — see urn:llm:models",
        available.join(", ")
    ))
}

/// `urn:llm:select` — deterministic capability-based selection: resolve a
/// `needs=` expression over the declared trait profiles and return the winning
/// backend's IRI (`text/plain`, pipeable) or its detail (`as=application/json`).
/// Selection over the declared profiles is a function of the registry and the
/// capability, so it is cacheable; once discovery asked a server, it is a live
/// fact and is not.
/// (The SPARQL power path is composition, not a dep: `urn:llm:models
/// as=text/turtle` is the same trait data as a queryable graph.)
pub struct SelectEndpoint {
    registry: Registry,
    transport: Arc<dyn HttpTransport>,
}

impl SelectEndpoint {
    fn new(registry: Registry, transport: Arc<dyn HttpTransport>) -> Self {
        SelectEndpoint {
            registry,
            transport,
        }
    }
}

#[async_trait]
impl Endpoint for SelectEndpoint {
    async fn invoke(&self, inv: &Invocation<'_>) -> Result<Representation> {
        let needs = inv.inline_str("needs")?;
        // The grammar first: a malformed `needs=` or `as=` costs no probe.
        parse_needs(needs)?;
        let face = requested_face(inv, &TEXT_OR_JSON)?;
        let (effective, probed) = effective_registry(&self.registry, &self.transport, inv).await;
        let winner = select_reachable(inv, &effective, needs, "urn:llm:select")?;
        let (media, bytes) = if face == "application/json" {
            let detail = json!({
                "backend": format!("urn:llm:{}:ask", winner.provider),
                "provider": winner.provider,
                "model": winner.default_model,
                "cost": winner.caps.cost,
                "vendor": winner.caps.vendor,
                "context": winner.caps.context,
                "batchAt": winner.caps.batch_at,
            });
            (
                "application/json",
                serde_json::to_vec(&detail).unwrap_or_default(),
            )
        } else {
            (
                "text/plain",
                format!("urn:llm:{}:ask", winner.provider).into_bytes(),
            )
        };
        Ok(with_cacheability(
            Representation::new(ReprType::new(media).with_param("charset", "utf-8"), bytes),
            probed,
        ))
    }

    fn name(&self) -> &str {
        "llm-select"
    }

    fn describe(&self) -> Description {
        Description::new("llm-select")
            .summary(
                "Capability-based selection: resolve `needs` (e.g. \"vision, ctx>=32k, \
                 cost<=cheap\") over the trait profiles of the backends this capability \
                 can reach, and return the winning backend IRI. Policy: \
                 cheapest-that-fits, then smallest context, then registry order.",
            )
            .verb(Verb::Source)
            .verb(Verb::Meta)
            .input(
                ArgSpec::new("needs")
                    .summary(
                        "comma-separated requirements: ctx>=N[k] · cost<=tier · cost=tier · \
                         modality=X (or bare text/vision/audio) · tools · json · vendor=X · \
                         vendor!=X (governance: e.g. no openai) · provider=name · \
                         provider!=name · batchAt<=N (load shape: N is YOUR fan-out width, \
                         and only a backend whose declared batching threshold is at or \
                         below it qualifies)",
                    )
                    .class(XSD_STRING),
            )
            .input(
                ArgSpec::new("as")
                    .summary("text/plain backend IRI (default) or application/json detail")
                    .class(XSD_STRING)
                    .one_of(TEXT_OR_JSON)
                    .default_value(TEXT_OR_JSON[0])
                    .optional(),
            )
            .output("text/plain;charset=utf-8")
            .output("application/json;charset=utf-8")
            // Its answer is a backend the caller can REACH, so a capability with
            // no net grant can never be answered: the floor states that up front
            // (and its discovery probes are net-gated besides).
            .requires(CAP_NET)
            // Discovery is best-effort, so no origin's failure reaches the caller; a
            // `needs` nothing satisfies is the untyped no-match (`Endpoint`).
            .fails(FailureClass::Unknown)
    }
}

/// POST a JSON payload to a provider, mapping transport failure to a transient
/// error ([`transport_failure`]; a 3xx is refused, [`refuse_redirect`]; a 4xx/5xx is
/// still a response — callers decide).
async fn post_json(
    transport: &dyn HttpTransport,
    url: &str,
    headers: &[(String, String)],
    payload: &Value,
) -> Result<Reply> {
    receive(post_response(transport, url, headers, payload).await?).await
}

async fn post_response(
    transport: &dyn HttpTransport,
    url: &str,
    headers: &[(String, String)],
    payload: &Value,
) -> Result<HttpResponse> {
    let body = serde_json::to_vec(payload)
        .map_err(|e| Error::Endpoint(format!("llm: encoding request failed: {e}")))?;
    transport
        .send(HttpRequest {
            method: Method::Post,
            url: url.to_string(),
            headers: headers.to_vec(),
            body,
        })
        .await
        .map_err(|e| transport_failure(&e, url))
        .and_then(|response| refuse_redirect(response, url))
}

/// A provider's 3xx, refused with a typed [`Error::Endpoint`] that names the status
/// and the `Location` (ledger #3471). A host transport returns a redirect as-is
/// (ikigai-http's contract), and this crate calls the transport directly, so a 3xx
/// reaches it. It is never followed here: following is ikigai-http's endpoint's job,
/// under the capability ACL re-run per hop, and a request body is never replayed at
/// a host the caller did not vet. Nor is it read as an answer: its body is the
/// redirect's, not the provider's. Every other status passes through unchanged.
fn refuse_redirect(response: HttpResponse, url: &str) -> Result<HttpResponse> {
    if !(300..400).contains(&response.status) {
        return Ok(response);
    }
    let location = response
        .header("location")
        .map(|l| format!("Location: {}", redacted_url(l)))
        .unwrap_or_else(|| "no Location".to_string());
    Err(Error::Endpoint(format!(
        "llm: provider at {} returned {} redirect, not followed (set base_url to where \
         the provider is); {location}",
        redacted_url(url),
        response.status
    )))
}

/// A provider's answer with its body collected. ikigai-http 0.4.0 hands a response
/// body over as a stream ([`ikigai_http::HttpBody`], ledger #2261). Non-streaming
/// answers are one JSON document, read whole, but never more than
/// [`DEFAULT_MAX_RESPONSE_BYTES`], ikigai-http's own endpoint limit.
struct Reply {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    /// An error answer whose body was over the limit or failed mid-read: the status
    /// still types the failure, so the body is described rather than allowed to hide it.
    body_unread: bool,
}

impl Reply {
    /// The first header whose name matches `name` case-insensitively.
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

/// Collect a response body within [`DEFAULT_MAX_RESPONSE_BYTES`]. A success whose body
/// is too large is [`Error::OverBudget`] (a failure mid-read is ikigai-http's transport
/// class); an error answer keeps its status, its body marked unread.
async fn receive(response: HttpResponse) -> Result<Reply> {
    let HttpResponse {
        status,
        headers,
        body,
    } = response;
    let (body, body_unread) = match body.collect(DEFAULT_MAX_RESPONSE_BYTES).await {
        Ok(body) => (body, false),
        Err(_) if status >= 400 => (Vec::new(), true),
        Err(e) => return Err(with_context(e, |m| format!("llm: {m}"))),
    };
    Ok(Reply {
        status,
        headers,
        body,
        body_unread,
    })
}

/// A request that got no answer at all, typed by ikigai-http's one table
/// ([`ikigai_http::status::transport_error`], ledger #1546): a timeout is
/// [`Error::Timeout`], and everything else, a refused connection, a DNS failure, a
/// connection dropped mid-answer, is [`Error::Unavailable`]. Both are transient, so
/// the reliability overlays (ikigai-throttle's Retry, CircuitBreaker and Failover)
/// engage in front of this module (ledger #88).
///
/// The table recognizes a timeout by the transport's WORDS with the URL removed, so a
/// host named `timeout.example` cannot type its own refusals. The message is this
/// crate's: the transport's string with the URL's `user:password@` scrubbed, because a
/// transport may quote the URL it was handed, credentials and all (ledger #1898).
fn transport_failure(error: &str, url: &str) -> Error {
    let message = scrub_userinfo(format!("llm transport error: {error}"), url);
    ikigai_http::status::transport_error(error, url, message)
}

/// An error ANSWER, typed by ikigai-http's one status table
/// ([`ikigai_http::status::response_error`], ledger #1546), which reads the WHOLE
/// response, so a `Retry-After` header (delay-seconds, or an HTTP-date measured on
/// the kernel's clock, [`Invocation::now`]) rides a 429 or a 503 as
/// [`Error::RetryAfter`]'s delay. Its rows, as this crate's callers see them: 401/403
/// [`Error::Refused`], 404/410 [`Error::NotFound`], 408/504 [`Error::Timeout`], 429
/// [`Error::RetryAfter`], 502 (and a 503 with no usable delay) [`Error::Unavailable`],
/// 500 and other 5xx [`Error::Endpoint`]. A status below 400 is not an error, and is
/// never passed here.
///
/// What a caller of `urn:llm:<provider>:ask` sees for a backend's 429 with
/// `Retry-After: 30`: the delay, the class, and the body's reason (never its echo).
///
/// ```
/// use std::sync::Arc;
/// use async_trait::async_trait;
/// use ikigai_core::{ArgRef, Capability, Error, FailureClass, Iri, Kernel, Request, Verb};
/// use ikigai_http::{HttpRequest, HttpResponse, HttpTransport};
/// use ikigai_llm::{space, OpenAiConfig, Registry};
///
/// struct RateLimited;
/// #[async_trait]
/// impl HttpTransport for RateLimited {
///     async fn send(&self, _: HttpRequest) -> Result<HttpResponse, String> {
///         Ok(HttpResponse {
///             status: 429,
///             headers: vec![("Retry-After".into(), "30".into())],
///             body: br#"{"error":{"message":"slow down"}}"#.to_vec().into(),
///         })
///     }
/// }
///
/// let llm = space(Arc::new(RateLimited), Registry::single(OpenAiConfig::ollama("m")));
/// let kernel = Kernel::new(Arc::new(llm));
/// let ask = Request::new(Verb::Source, Iri::parse("urn:llm:ollama:ask").unwrap())
///     .with_arg("prompt", ArgRef::Inline(b"hi".to_vec()))
///     .with_arg("model", ArgRef::Inline(b"m".to_vec()));
/// let err = futures::executor::block_on(kernel.issue(ask, &Capability::root())).unwrap_err();
/// assert!(matches!(err, Error::RetryAfter { .. }));
/// assert_eq!(err.class(), FailureClass::RetryAfter);
/// assert_eq!(err.retry_after_millis(), Some(30_000));
/// assert_eq!(
///     err.to_string(),
///     "retry after 30000 ms: rate-limited: llm backend returned 429: slow down"
/// );
/// ```
fn status_failure(inv: &Invocation<'_>, response: &Reply, message: String) -> Error {
    // The table reads the status and headers only; the body was collected already.
    let head = HttpResponse {
        status: response.status,
        headers: response.headers.clone(),
        body: Default::default(),
    };
    ikigai_http::status::response_error(&head, inv.now(), message.clone())
        // Unreachable: every caller checks `status >= 400` first. If one ever did
        // not, a success read as a failure is still a failure, never a panic.
        .unwrap_or(Error::Endpoint(message))
}

/// Reword an error with context and KEEP its type, a delay included: wrapping a
/// transient failure in a permanent `Endpoint` hides it from the overlays, and
/// wrapping a `RetryAfter`, a `Refused` or a `NotFound` loses the retry rule its class
/// carries (ledger #1546). A type with no message of its own to carry is reworded as
/// `Endpoint`, as before.
fn with_context(error: Error, context: impl FnOnce(&str) -> String) -> Error {
    match error {
        Error::Timeout(m) => Error::Timeout(context(&m)),
        Error::Unavailable(m) => Error::Unavailable(context(&m)),
        Error::Endpoint(m) => Error::Endpoint(context(&m)),
        Error::Denied(d) => {
            // Reworded with the scopes the caller lacked kept (core 0.4's structured denial).
            let message = context(d.message());
            Error::Denied(d.reworded(message))
        }
        Error::Refused(m) => Error::Refused(context(&m)),
        Error::NotFound(m) => Error::NotFound(context(&m)),
        Error::Conflict(m) => Error::Conflict(context(&m)),
        Error::RetryAfter { delay, detail } => Error::RetryAfter {
            delay,
            detail: context(&detail),
        },
        Error::OverBudget { detail } => Error::OverBudget {
            detail: context(&detail),
        },
        Error::Unsupported { verb, detail } => Error::Unsupported {
            verb,
            detail: context(&detail),
        },
        other => Error::Endpoint(context(&other.to_string())),
    }
}

/// One installed model: its name and — where the provider reports it — its
/// size in bytes, so hosts can make machine-fitness decisions (co-load budgets,
/// smallest-first defaults).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstalledModel {
    /// The model id, e.g. `llama3.2:3b`.
    pub model: String,
    /// Size in bytes, when the provider reports one (Ollama's `/api/tags` does;
    /// the OpenAI-compat listing doesn't).
    pub size: Option<u64>,
    /// What the model can do (`completion`, `embedding`, `tools`, …), where the
    /// provider reports it (Ollama's `/api/show`). Empty = unknown, and unknown
    /// passes every `supports` check — providers that don't report capabilities
    /// keep working.
    ///
    /// **Ollama's vocabulary only.** An OpenAI-compat listing may carry a
    /// `capabilities` array too, but it is a DIFFERENT vocabulary (rapid-mlx
    /// answers `["text","tools"]` — modality plus tools, no `completion` term),
    /// and folding it in here would make every such model fail
    /// `supports=completion` and vanish from the very list discovery reads.
    /// Those facts go to [`InstalledModel::advertised`] instead.
    pub capabilities: Vec<String>,
    /// Capability facts the listing advertised **about this model** — context
    /// window, modalities, tool support — where the server reports them
    /// (rapid-mlx's `/v1/models` does; Ollama's `/api/tags` and the plain
    /// OpenAI-compat listing don't). Never carries `cost` or `vendor`: those
    /// are governance, and a server is not a trustworthy witness about itself.
    pub advertised: Option<Caps>,
}

/// The capability facts an OpenAI-compat listing entry advertises about its
/// model — `context_window`, `modality`, and a `capabilities` array (rapid-mlx
/// serves all three). `None` when the entry says nothing beyond its id.
///
/// **`cost` and `vendor` are structurally absent here, and that is the point.**
/// They are governance, not capability: `vendor` is the axis a `needs=`
/// exclusion works on (`vendor!=openai`), and a provider that declared no
/// vendor cannot pass an exclusion *because it might be that vendor*. A server
/// that self-reports `owned_by: "rapid-mlx"` must not be able to launder itself
/// past a policy by saying so — so the discovered profile has no field to put
/// it in, rather than a precedence rule that could later be reordered.
fn listing_caps(entry: &Value) -> Option<Caps> {
    let mut caps = Caps::default();
    let mut found = false;
    if let Some(context) = entry["context_window"].as_u64() {
        caps.context = Some(context);
        found = true;
    }
    if let Some(modality) = entry["modality"].as_str() {
        caps.modalities.push(modality.to_string());
        found = true;
    }
    if let Some(list) = entry["capabilities"].as_array() {
        let has = |name: &str| list.iter().any(|c| c.as_str() == Some(name));
        caps.tools = Some(has("tools"));
        // The array mixes tool support with modality names; take the modalities
        // it names and leave the rest (an unknown term is not a fact we model).
        for modality in ["text", "vision", "audio"] {
            if has(modality) && !caps.modalities.iter().any(|m| m == modality) {
                caps.modalities.push(modality.to_string());
            }
        }
        found = true;
    }
    found.then_some(caps)
}

/// The model a provider serves, and what the server says about it: the
/// **configured** id when the provider pinned one (no network — a pinned
/// provider costs exactly what it did before), else the model the backend is
/// serving **right now**.
///
/// Discovery reuses the one ordering rule the crate already has —
/// [`installed_models`] is smallest-first and `supports=completion`-filtered —
/// so a big model stays an explicit choice (`model=` / `needs=`) and never an
/// accident of list order. More than one model served is a legitimate state,
/// not an error: the ordering rule resolves it (rapid-mlx lists its canonical
/// id and a lowercase alias for the same weights today, so erroring would break
/// a live server for no gain). Pin a `model` to say which one you meant.
///
/// Failure names the `base_url` and stops. There is deliberately **no
/// cross-provider fallback**: silently answering from a different backend would
/// defeat every governance term a caller expressed.
async fn resolve_model(
    transport: &dyn HttpTransport,
    inv: &Invocation<'_>,
    config: &OpenAiConfig,
    who: &str,
) -> Result<(String, Option<Caps>)> {
    if let Some(model) = &config.default_model {
        return Ok((model.clone(), None));
    }
    let models = installed_models(transport, inv, config)
        .await
        .map_err(|e| match e {
            // A capability refusal keeps its type: "you may not reach this
            // host" is a different failure from "the host did not answer",
            // and wrapping it would turn the permanent, typed `Denied` into a
            // retryable-looking endpoint error.
            denied @ Error::Denied(_) => denied,
            // And a transient one keeps ITS type: a server that is down or slow
            // is what Retry and Failover are for (ledger #88).
            other => with_context(other, |why| {
                format!(
                    "{who}: could not discover a model at `{}` — this provider declares no \
                     `model`, and listing the server's models failed: {why}",
                    redacted_url(&config.base_url)
                )
            }),
        })?;
    models
        .into_iter()
        .find(|m| model_supports(m, "completion"))
        .map(|m| {
            let mut advertised = m.advertised;
            if !m.capabilities.is_empty() {
                advertised.get_or_insert_with(Caps::default).tools =
                    Some(m.capabilities.iter().any(|c| c == "tools"));
            }
            (m.model, advertised)
        })
        .ok_or_else(|| {
            Error::Endpoint(format!(
                "{who}: could not discover a model at `{}` — this provider declares no \
                 `model`, and the server listed no chat-capable model",
                redacted_url(&config.base_url)
            ))
        })
}

/// Whether a model can serve `what` (`completion`, `embedding`, …). Unknown
/// capabilities pass: no facts, no policy.
fn model_supports(m: &InstalledModel, what: &str) -> bool {
    m.capabilities.is_empty() || m.capabilities.iter().any(|c| c == what)
}

/// The models actually available at the provider right now, **smallest-first**
/// where sizes are known. A declared `vendor: "ollama"` uses the native
/// `/api/tags` (which reports sizes); anything else — or a tags failure — falls
/// back to the OpenAI-compat `GET {base}/models` listing (names only, server
/// order). Net-gated like every provider call. Backs
/// `urn:llm:<provider>:installed` and the default-model fallback — so "first
/// installed" means "cheapest to run": big models are an explicit choice
/// (`model=` / `needs=`), never an accident of list order.
async fn installed_models(
    transport: &dyn HttpTransport,
    inv: &Invocation<'_>,
    config: &OpenAiConfig,
) -> Result<Vec<InstalledModel>> {
    if config.caps.vendor.as_deref() == Some("ollama") {
        if let Ok(mut models) = installed_via_tags(transport, inv, config).await {
            if !models.is_empty() {
                models.sort_by_key(|m| m.size.unwrap_or(u64::MAX));
                annotate_capabilities(transport, inv, config, &mut models).await;
                return Ok(models);
            }
        }
    }
    let url = require_net(
        inv,
        &config.base_url,
        "models",
        &format!("urn:llm:{}:installed", config.provider),
    )?;
    let response = receive(get(transport, inv, config, url).await?).await?;
    if response.status >= 400 {
        return Err(status_failure(
            inv,
            &response,
            format!(
                "urn:llm:{}:installed: provider returned {}",
                config.provider, response.status
            ),
        ));
    }
    let v: Value = serde_json::from_slice(&response.body)
        .map_err(|e| Error::Endpoint(format!("llm: model list was not JSON: {e}")))?;
    Ok(v["data"]
        .as_array()
        .map(|models| {
            models
                .iter()
                .filter_map(|m| m["id"].as_str().map(|id| (id, m)))
                .map(|(id, entry)| InstalledModel {
                    model: id.to_string(),
                    size: None,
                    capabilities: Vec::new(),
                    advertised: listing_caps(entry),
                })
                .collect()
        })
        .unwrap_or_default())
}

/// Enrich an Ollama listing with per-model capabilities via `/api/show` — the
/// fact that separates chat models from embedders. Best-effort: any failure
/// leaves that model's capabilities unknown (empty), which every check treats
/// as capable.
async fn annotate_capabilities(
    transport: &dyn HttpTransport,
    inv: &Invocation<'_>,
    config: &OpenAiConfig,
    models: &mut [InstalledModel],
) {
    let root = config
        .base_url
        .trim_end_matches('/')
        .trim_end_matches("/v1");
    let url = format!("{root}/api/show");
    let Ok(parsed) = url::Url::parse(&url) else {
        return;
    };
    if !may_reach(inv, &parsed) {
        return;
    }
    let Ok(headers) = provider_headers(inv, config, true).await else {
        return;
    };
    for m in models.iter_mut() {
        let Ok(response) = post_json(transport, &url, &headers, &json!({ "model": m.model })).await
        else {
            continue;
        };
        if response.status >= 400 {
            continue;
        }
        let Ok(v) = serde_json::from_slice::<Value>(&response.body) else {
            continue;
        };
        if let Some(caps) = v["capabilities"].as_array() {
            m.capabilities = caps
                .iter()
                .filter_map(|c| c.as_str().map(str::to_string))
                .collect();
        }
    }
}

/// Ollama's native listing — names AND sizes. Only called for a declared
/// ollama vendor (the same opt-in rule as trait discovery).
async fn installed_via_tags(
    transport: &dyn HttpTransport,
    inv: &Invocation<'_>,
    config: &OpenAiConfig,
) -> Result<Vec<InstalledModel>> {
    let root = config
        .base_url
        .trim_end_matches('/')
        .trim_end_matches("/v1");
    let url = format!("{root}/api/tags");
    let parsed = url::Url::parse(&url).map_err(|e| {
        Error::Endpoint(format!(
            "llm: bad base_url `{}`: {e}",
            redacted_url(&config.base_url)
        ))
    })?;
    if !may_reach(inv, &parsed) {
        return Err(net_denied(
            &format!("urn:llm:{}:installed", config.provider),
            parsed.host_str().unwrap_or(""),
        ));
    }
    let response = receive(get(transport, inv, config, url).await?).await?;
    if response.status >= 400 {
        return Err(status_failure(
            inv,
            &response,
            format!("llm: /api/tags returned {}", response.status),
        ));
    }
    let v: Value = serde_json::from_slice(&response.body)
        .map_err(|e| Error::Endpoint(format!("llm: /api/tags was not JSON: {e}")))?;
    Ok(v["models"]
        .as_array()
        .map(|models| {
            models
                .iter()
                .filter_map(|m| {
                    m["name"].as_str().map(|name| InstalledModel {
                        model: name.to_string(),
                        size: m["size"].as_u64(),
                        capabilities: Vec::new(),
                        // Ollama's tags listing carries no capability facts;
                        // `/api/show` fills them via `discovered_caps`.
                        advertised: None,
                    })
                })
                .collect()
        })
        .unwrap_or_default())
}

/// A capability-checked-elsewhere GET to a provider, carrying its headers and
/// mapping transport failure to a transient error ([`transport_failure`];
/// credentials scrubbed from it).
async fn get(
    transport: &dyn HttpTransport,
    inv: &Invocation<'_>,
    config: &OpenAiConfig,
    url: String,
) -> Result<HttpResponse> {
    transport
        .send(HttpRequest {
            method: Method::Get,
            url: url.clone(),
            headers: provider_headers(inv, config, false).await?,
            body: Vec::new(),
        })
        .await
        .map_err(|e| transport_failure(&e, &url))
        .and_then(|response| refuse_redirect(response, &url))
}

/// `urn:llm:<provider>:installed` — what the provider can actually serve right
/// now, as a newline list (pipeable; `as=application/json` for an array). The
/// complement of `urn:llm:models`: models/config say what's CONFIGURED, this
/// says what's INSTALLED. Uncacheable — a live fact (pulls change it).
pub struct InstalledEndpoint {
    /// `llm-<provider>-installed`: one id per bound backend (ledger #2637).
    id: String,
    config: OpenAiConfig,
    transport: Arc<dyn HttpTransport>,
}

impl InstalledEndpoint {
    fn new(config: OpenAiConfig, transport: Arc<dyn HttpTransport>) -> Self {
        InstalledEndpoint {
            id: format!("llm-{}-installed", config.provider),
            config,
            transport,
        }
    }
}

#[async_trait]
impl Endpoint for InstalledEndpoint {
    async fn invoke(&self, inv: &Invocation<'_>) -> Result<Representation> {
        let supports = optional_str(inv, "supports")?;
        let face = requested_face(inv, &TEXT_OR_JSON)?;
        let mut models = installed_models(self.transport.as_ref(), inv, &self.config).await?;
        if let Some(want) = supports {
            models.retain(|m| model_supports(m, want));
        }
        let (media, bytes) = if face == "application/json" {
            let detail: Vec<Value> = models
                .iter()
                .map(
                    |m| json!({ "model": m.model, "size": m.size, "capabilities": m.capabilities }),
                )
                .collect();
            (
                "application/json",
                serde_json::to_vec(&detail).unwrap_or_default(),
            )
        } else {
            let names: Vec<&str> = models.iter().map(|m| m.model.as_str()).collect();
            ("text/plain", names.join("\n").into_bytes())
        };
        Ok(Representation::new(
            ReprType::new(media).with_param("charset", "utf-8"),
            bytes,
        ))
    }

    fn name(&self) -> &str {
        &self.id
    }

    fn describe(&self) -> Description {
        let description = Description::new(&self.id)
            .summary(
                "The models the provider can actually serve right now (newline list; \
                 as=application/json for an array). Live fact — uncacheable. The \
                 complement of urn:llm:models: configured vs installed.",
            )
            .verb(Verb::Source)
            .verb(Verb::Meta)
            .input(
                ArgSpec::new("as")
                    .summary("text/plain newline list (default) or application/json")
                    .class(XSD_STRING)
                    .one_of(TEXT_OR_JSON)
                    .default_value(TEXT_OR_JSON[0])
                    .optional(),
            )
            .input(
                ArgSpec::new("supports")
                    .summary(
                        "keep only models with this capability (completion, embedding, \
                         tools, …); models whose capabilities are unknown always pass",
                    )
                    .class(XSD_STRING)
                    .optional(),
            )
            .output("text/plain;charset=utf-8")
            .output("application/json;charset=utf-8")
            .requires(CAP_NET);
        fails_like_an_origin(requires_use(description, &self.config))
    }
}

// ---- liveness -----------------------------------------------------------------

/// `urn:llm:<provider>:up` — a boolean liveness resource: `true` if the provider
/// answers a cheap `GET {base_url}/models`, else `false`. Made for
/// `urn:fn:conditional` (`if=urn:llm:ollama:up then=<demo> else=<offline note>`),
/// so LLM demos degrade gracefully instead of erroring when the server is down.
/// Deliberately **uncacheable** — liveness is a live fact. A capability that
/// cannot reach the host is an error, not `false` (denied ≠ down).
pub struct UpEndpoint {
    /// `llm-<provider>-up`: one id per bound backend (ledger #2637).
    id: String,
    config: OpenAiConfig,
    transport: Arc<dyn HttpTransport>,
}

impl UpEndpoint {
    fn new(config: OpenAiConfig, transport: Arc<dyn HttpTransport>) -> Self {
        UpEndpoint {
            id: format!("llm-{}-up", config.provider),
            config,
            transport,
        }
    }
}

#[async_trait]
impl Endpoint for UpEndpoint {
    async fn invoke(&self, inv: &Invocation<'_>) -> Result<Representation> {
        let url = require_net(
            inv,
            &self.config.base_url,
            "models",
            &format!("urn:llm:{}:up", self.config.provider),
        )?;
        // The status is the whole answer: the body is dropped unread.
        let alive = match get(self.transport.as_ref(), inv, &self.config, url).await {
            Ok(response) => response.status < 400,
            Err(_) => false, // unreachable server = down, not an error
        };
        Ok(Representation::new(
            ReprType::new("text/plain").with_param("charset", "utf-8"),
            if alive {
                b"true".to_vec()
            } else {
                b"false".to_vec()
            },
        ))
    }

    fn name(&self) -> &str {
        &self.id
    }

    fn describe(&self) -> Description {
        let description = Description::new(&self.id)
            .summary(
                "Boolean liveness: `true` if the provider answers a cheap GET, else \
                 `false`. Branch on it with urn:fn:conditional to degrade gracefully.",
            )
            .verb(Verb::Source)
            .verb(Verb::Meta)
            .output("text/plain;charset=utf-8")
            .requires(CAP_NET)
            // A server that does not answer is `false`, not an error; only a
            // `base_url` that does not parse fails, untyped (`Endpoint`).
            .fails(FailureClass::Unknown);
        requires_use(description, &self.config)
    }
}

/// Gate an outbound call by the per-host net capability and return the full URL:
/// `{base_url}/{path}` checked via [`may_reach`]. Shared by every endpoint here
/// that touches the provider.
fn require_net(inv: &Invocation<'_>, base_url: &str, path: &str, who: &str) -> Result<String> {
    let url = format!("{}/{path}", base_url.trim_end_matches('/'));
    let parsed = url::Url::parse(&url).map_err(|e| {
        Error::Endpoint(format!(
            "{who}: bad base_url `{}`: {e}",
            redacted_url(base_url)
        ))
    })?;
    if !may_reach(inv, &parsed) {
        return Err(net_denied(who, parsed.host_str().unwrap_or("")));
    }
    Ok(url)
}

/// Does this invocation's capability reach `url`? Host, **port** and path, judged
/// exactly the way ikigai-http's own endpoints judge them: with the URL's real
/// port, or its scheme's default when it names none. The port-less
/// `net_allows` treats the port as unknown, so a grant scoped to one port
/// (`urn:cap:net:localhost:8000`) would reach every other port on that host and a
/// deny on one port would refuse them all. Every gate in this crate goes through
/// here; there is no second spelling to drift.
fn may_reach(inv: &Invocation<'_>, url: &url::Url) -> bool {
    ikigai_http::net_allows_port(
        inv.capability,
        url.host_str().unwrap_or(""),
        url.port_or_known_default(),
        url.path(),
    )
}

/// The headers every request to a provider carries: the bearer key when the
/// provider has one, and a JSON content type when there is a body. One place
/// builds them, so a route that forgets the key cannot exist — before it did,
/// the chat call sent the key while the listing, liveness and `/api/show` calls
/// sent nothing, so a keyed provider read as down and a keyed discovering
/// provider could not answer at all.
///
/// A key that is not an RFC 6750 `b64token` is refused here, before any request
/// is built, so a configured key carrying a CR/LF can never become a second header
/// at a transport that does not police header bytes.
///
/// A provider naming an `api_key_secret` has its key read here, per request,
/// through the host's [`SecretReader`] ([`secret_key`]); the key lives only in
/// the returned header.
async fn provider_headers(
    inv: &Invocation<'_>,
    config: &OpenAiConfig,
    json_body: bool,
) -> Result<Vec<(String, String)>> {
    let mut headers = Vec::new();
    if json_body {
        headers.push(("Content-Type".to_string(), "application/json".to_string()));
    }
    if let Some(key) = &config.api_key {
        headers.push(("Authorization".to_string(), bearer(&config.provider, key)?));
    }
    if let Some(name) = &config.api_key_secret {
        let key = secret_key(inv, config, name).await?;
        headers.push(("Authorization".to_string(), bearer(&config.provider, &key)?));
    }
    Ok(headers)
}

/// `urn:secret:<name>` for `provider`'s `api_key_secret`, or a refusal naming
/// the provider and the rule. A name beginning with `-` is refused because
/// ikigai-secret refuses one (its scope would read as an exclusion), and an
/// empty one names nothing.
fn secret_iri(provider: &str, name: &str) -> Result<Iri> {
    let refuse = |why: &str| {
        Error::Endpoint(format!(
            "urn:llm:config: provider `{provider}` has an api_key_secret `{name}` that \
             cannot name a secret: {why}"
        ))
    };
    if name.is_empty() {
        return Err(refuse("it is empty"));
    }
    if name.starts_with('-') {
        return Err(refuse("a secret name never begins with `-`"));
    }
    if name
        .chars()
        .any(|c| c.is_whitespace() || c.is_control() || "/?#".contains(c))
    {
        return Err(refuse(
            "it holds whitespace, a control character, `/`, `?` or `#`",
        ));
    }
    Iri::parse(format!("urn:secret:{name}")).map_err(|e| refuse(&e.to_string()))
}

/// The key `config` names by `api_key_secret`, read at request time through the
/// host's [`SecretReader`], and only for a caller holding the provider's
/// [`use_scope`]. The check is here as well as in each action's declared
/// `requires` because the inventory and selection faces (`urn:llm:models`,
/// `urn:llm:select`, the facade's `needs=`) probe every provider without
/// declaring each one's scope: for a caller without it, the probe is refused
/// before the key is read and before anything is sent. Surrounding whitespace is
/// trimmed (a secret written with `echo` ends in a newline; no Bearer token
/// holds whitespace).
///
/// A failure keeps its class (`denied` for a caller without the scope, `not
/// found` for an absent secret) and names the provider and the SECRET — never
/// a value: on failure there is none, and on success the key goes only into the
/// `Authorization` header, where [`bearer`] refuses one that is not a token
/// without quoting it.
async fn secret_key(inv: &Invocation<'_>, config: &OpenAiConfig, name: &str) -> Result<String> {
    secret_iri(&config.provider, name)?;
    let context = |m: &str| {
        format!(
            "urn:llm:{}: api_key_secret `{name}` could not be read ({m})",
            config.provider
        )
    };
    let scope = use_scope(&config.provider);
    if !inv.capability.allows(&scope) {
        return Err(Error::Denied(
            context(&format!("using this provider requires `{scope}`")).into(),
        ));
    }
    let Some(secrets) = &config.secrets else {
        return Err(Error::Endpoint(context(
            "the host gave no SecretReader: mount with `space_with_secrets`",
        )));
    };
    let bytes = secrets.read(name).map_err(|e| with_context(e, context))?;
    let key = String::from_utf8(bytes)
        .map_err(|_| Error::Endpoint(context("the secret is not UTF-8")))?;
    Ok(key.trim().to_string())
}

/// The `Authorization` value for `provider`'s key: the ecosystem's one Bearer
/// builder (`ikigai_http::auth`, RFC 6750 §2.1), not a hand-formatted string. Every
/// key an LLM provider issues fits `b64token` (letters, digits and `-._~+/`, then
/// `=`); a key an operator chose for a local server must fit it too. The refusal
/// names the provider and the rule, never the key: `urn:llm:config` and every error
/// face answer under no capability at all.
fn bearer(provider: &str, key: &str) -> Result<String> {
    ikigai_http::auth::bearer(key)
        .map(ikigai_http::auth::Authorization::into_string)
        .map_err(|e| {
            Error::Endpoint(format!(
                "urn:llm:config: provider `{provider}` has an api_key that is not a Bearer \
                 token ({}): {e}",
                e.code()
            ))
        })
}

/// The `user:password` part of a URL's authority, if it has one — taken from the
/// text, not a parse, so it matches the spelling a transport echoes back and
/// works on a URL too malformed to parse.
fn userinfo(url: &str) -> Option<&str> {
    let after_scheme = url.split_once("://")?.1;
    let authority = after_scheme
        .split(['/', '?', '#'])
        .next()
        .unwrap_or(after_scheme);
    authority.rsplit_once('@').map(|(info, _)| info)
}

/// A `base_url` fit to show: its userinfo removed. A basic-auth reverse proxy
/// takes its credentials in the URL (`https://user:pass@host/v1`), and
/// `urn:llm:config` answers under no capability at all — so every face and every
/// error that names a `base_url` names this instead. A URL without userinfo
/// comes back verbatim.
fn redacted_url(url: &str) -> String {
    match userinfo(url) {
        Some(info) => url.replacen(&format!("{info}@"), "", 1),
        None => url.to_string(),
    }
}

/// `text` with `url`'s userinfo removed wherever it appears — for an error a
/// transport composed, which may quote the URL it was handed (ureq's do).
fn scrub_userinfo(text: String, url: &str) -> String {
    match userinfo(url) {
        Some(info) if !info.is_empty() => text.replace(&format!("{info}@"), ""),
        _ => text,
    }
}

/// The per-host refusal: a typed, permanent [`Error::Denied`] — the same error
/// the kernel's own floor raises when no `urn:cap:net:*` grant is held at all,
/// so a caller, a trace and a wire error see one shape for "not authorized"
/// whichever gate refused. It names the host (a grant is the fix), never the
/// prompt.
fn net_denied(who: &str, host: &str) -> Error {
    Error::Denied(
        format!("{who}: capability does not allow reaching `{host}` (needs urn:cap:net:{host})")
            .into(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use ikigai_core::{ArgRef, Capability, Kernel, Resolution, Scope, Space};
    use std::sync::Mutex;

    fn block_on<F: std::future::Future>(f: F) -> F::Output {
        futures::executor::block_on(f)
    }

    /// A canned OpenAI-compatible response; records the request it was sent.
    struct MockTransport {
        status: u16,
        body: Vec<u8>,
        last: Mutex<Option<HttpRequest>>,
    }

    impl MockTransport {
        fn new(body: &str) -> Arc<Self> {
            Arc::new(MockTransport {
                status: 200,
                body: body.as_bytes().to_vec(),
                last: Mutex::new(None),
            })
        }
    }

    #[async_trait]
    impl HttpTransport for MockTransport {
        async fn send(&self, request: HttpRequest) -> std::result::Result<HttpResponse, String> {
            *self.last.lock().unwrap() = Some(request);
            Ok(HttpResponse {
                status: self.status,
                headers: vec![],
                body: self.body.clone().into(),
            })
        }
    }

    const CANNED: &str = r#"{"model":"llama3.1","choices":[{"message":{"role":"assistant","content":"Hello there!"},"finish_reason":"stop"}],"usage":{"total_tokens":7}}"#;

    fn kernel_with(mock: Arc<MockTransport>) -> Kernel {
        Kernel::new(Arc::new(space(mock, OpenAiConfig::ollama("llama3.1"))))
    }

    fn ask(iri: &str, prompt: &str) -> Request {
        Request::new(Verb::Source, Iri::parse(iri).unwrap())
            .with_arg("prompt", ArgRef::Inline(prompt.as_bytes().to_vec()))
    }

    #[test]
    fn description_ids_are_labels_not_iris() {
        // A `Description::id` is the endpoint's LABEL — it names the
        // implementation, while the binding IRI names the resource. Using the
        // IRI for both made a wire listing read `urn:llm:ask → urn:llm:ask`
        // (scoped_entries pairs endpoint-IRI with id) and produced malformed
        // catalog skolems (`urn:ikigai:endpoint:urn:llm:ask:action:source`).
        // The id must match `name()`, as everywhere else in the ecosystem.
        let mock = MockTransport::new(CANNED);
        let config = OpenAiConfig::ollama("llama3.1");
        let facade = AskFacade::new(Registry::single(config.clone()), Arc::clone(&mock) as _);
        let backend = OpenAiBackend::new(config.clone(), Arc::clone(&mock) as _);
        let installed = InstalledEndpoint::new(config.clone(), Arc::clone(&mock) as _);
        let model = ModelEndpoint::new(config.clone(), Arc::clone(&mock) as _);
        let up = UpEndpoint::new(config, Arc::clone(&mock) as _);

        for (id, name) in [
            (facade.describe().id, facade.name().to_string()),
            (backend.describe().id, backend.name().to_string()),
            (installed.describe().id, installed.name().to_string()),
            (model.describe().id, model.name().to_string()),
            (up.describe().id, up.name().to_string()),
        ] {
            assert!(
                !id.starts_with("urn:"),
                "a description id is a label, not an IRI: {id}"
            );
            assert_eq!(id, name, "an endpoint describes itself by its own name");
        }
        assert_eq!(facade.describe().id, "llm-ask");
        assert_eq!(backend.describe().id, "llm-ollama-ask");
        assert_eq!(installed.describe().id, "llm-ollama-installed");
        assert_eq!(model.describe().id, "llm-ollama-model");
        assert_eq!(up.describe().id, "llm-ollama-up");
    }

    /// One endpoint type is bound once per configured backend, and a door binds
    /// by name: each instance must carry its backend's name, so no id names two
    /// endpoints (ledger #2637). Two backends in one space: eight distinct
    /// names, each matching its description, and none of the old shared ones.
    #[test]
    fn two_backends_in_one_space_have_distinct_endpoint_ids() {
        let mock = MockTransport::new(CANNED);
        let registry = Registry {
            providers: vec![
                OpenAiConfig::ollama("llama3.1"),
                OpenAiConfig::discovering("big", "http://localhost:8000/v1"),
            ],
            default: "ollama".to_string(),
        };
        let space = space(mock as _, registry);
        let mut names = std::collections::BTreeSet::new();
        for provider in ["ollama", "big"] {
            for kind in ["ask", "up", "installed", "model"] {
                let iri = format!("urn:llm:{provider}:{kind}");
                let request = Request::new(Verb::Meta, Iri::parse(&iri).unwrap());
                let Resolution::Hit(hit) = space.resolve(&request, &Scope::empty()) else {
                    panic!("{iri} is bound")
                };
                let name = hit.endpoint.name().to_string();
                assert_eq!(name, format!("llm-{provider}-{kind}"), "{iri}");
                assert_eq!(hit.endpoint.describe().id, name, "{iri}");
                assert!(names.insert(name), "{iri}: an id names two endpoints");
            }
        }
        assert_eq!(names.len(), 8);
        for old in ["llm-openai", "llm-up", "llm-installed", "llm-model"] {
            assert!(!names.contains(old), "the shared id `{old}` is gone");
        }
    }

    #[test]
    fn backend_posts_chat_completions_and_returns_text() {
        let mock = MockTransport::new(CANNED);
        let kernel = kernel_with(Arc::clone(&mock));
        let out =
            block_on(kernel.issue(ask("urn:llm:ollama:ask", "hi"), &Capability::root())).unwrap();
        assert_eq!(out.bytes, b"Hello there!");

        let sent = mock.last.lock().unwrap().clone().unwrap();
        assert_eq!(sent.method, Method::Post);
        assert_eq!(sent.url, "http://localhost:11434/v1/chat/completions");
        let body: Value = serde_json::from_slice(&sent.body).unwrap();
        assert_eq!(body["model"], "llama3.1");
        assert_eq!(body["stream"], true);
        assert_eq!(body["messages"][0]["role"], "user");
        assert_eq!(body["messages"][0]["content"], "hi");
    }

    #[test]
    fn a_traced_ask_labels_model_provider_and_cost() {
        struct Rec(Mutex<Vec<ikigai_core::TraceEvent>>);
        impl ikigai_core::Tracer for Rec {
            fn record(&self, event: ikigai_core::TraceEvent) {
                self.0.lock().unwrap().push(event);
            }
        }
        let mock = MockTransport::new(CANNED);
        let kernel = kernel_with(Arc::clone(&mock));
        let rec = Arc::new(Rec(Mutex::new(Vec::new())));
        block_on(kernel.issue_traced(
            ask("urn:llm:ollama:ask", "hi"),
            &Capability::root(),
            rec.clone(),
        ))
        .unwrap();
        let events = rec.0.lock().unwrap().clone();
        let ask_event = events
            .iter()
            .find(|e| e.target == "urn:llm:ollama:ask")
            .expect("the ask span is recorded");
        // The trace answers "on which model, at which provider/tier" by name.
        let has = |k: &str, v: &str| ask_event.notes.contains(&(k.to_string(), v.to_string()));
        assert!(has("model", "llama3.1"), "notes: {:?}", ask_event.notes);
        assert!(has("provider", "ollama"));
        assert!(has("cost", "local"));
    }

    #[test]
    fn facade_routes_to_the_default_provider_backend() {
        let mock = MockTransport::new(CANNED);
        let kernel = kernel_with(Arc::clone(&mock));
        // urn:llm:ask (no provider=) must re-issue to urn:llm:ollama:ask.
        let out = block_on(kernel.issue(ask("urn:llm:ask", "hi"), &Capability::root())).unwrap();
        assert_eq!(out.bytes, b"Hello there!");
        assert!(
            mock.last.lock().unwrap().is_some(),
            "the backend was reached"
        );
    }

    #[test]
    fn system_prompt_is_prepended() {
        let mock = MockTransport::new(CANNED);
        let kernel = kernel_with(Arc::clone(&mock));
        let req = ask("urn:llm:ollama:ask", "hi")
            .with_arg("system", ArgRef::Inline(b"be terse".to_vec()));
        block_on(kernel.issue(req, &Capability::root())).unwrap();
        let sent = mock.last.lock().unwrap().clone().unwrap();
        let body: Value = serde_json::from_slice(&sent.body).unwrap();
        assert_eq!(body["messages"][0]["role"], "system");
        assert_eq!(body["messages"][0]["content"], "be terse");
        assert_eq!(body["messages"][1]["role"], "user");
    }

    #[test]
    fn json_envelope_when_requested() {
        let mock = MockTransport::new(CANNED);
        let kernel = kernel_with(mock);
        let req = ask("urn:llm:ollama:ask", "hi")
            .with_arg("as", ArgRef::Inline(b"application/json".to_vec()));
        let out = block_on(kernel.issue(req, &Capability::root())).unwrap();
        let v: Value = serde_json::from_slice(&out.bytes).unwrap();
        assert_eq!(v["text"], "Hello there!");
        assert_eq!(v["model"], "llama3.1");
        assert_eq!(v["finish_reason"], "stop");
    }

    #[test]
    fn network_capability_is_required() {
        let mock = MockTransport::new(CANNED);
        let kernel = kernel_with(mock);
        let none = Capability::root().attenuate(Vec::<String>::new());
        let denied = block_on(kernel.issue(ask("urn:llm:ollama:ask", "hi"), &none));
        assert!(denied.is_err(), "no net capability -> denied");
    }

    #[test]
    fn a_host_scoped_capability_authorizes_that_host() {
        let mock = MockTransport::new(CANNED);
        let kernel = kernel_with(mock);
        // Ollama's default base_url is http://localhost:11434/v1 -> host "localhost".
        let scoped = Capability::root().attenuate(["urn:cap:net:localhost".to_string()]);
        let out = block_on(kernel.issue(ask("urn:llm:ollama:ask", "hi"), &scoped)).unwrap();
        assert_eq!(out.bytes, b"Hello there!");
    }

    const TWO_PROVIDERS: &str = r#"{
        "default": "fast",
        "providers": {
            "fast":   { "base_url": "http://localhost:11434/v1", "model": "llama3.2:3b",
                        "caps": { "context": 131072, "modalities": ["text"], "tools": true,
                                  "cost": "local", "params": "3B" } },
            "remote": { "base_url": "https://api.example.com/v1", "model": "gpt-4o", "api_key": "sk-SECRET" }
        }
    }"#;

    #[test]
    fn from_json_parses_a_multi_provider_registry() {
        let reg = Registry::from_json(TWO_PROVIDERS).unwrap();
        assert_eq!(reg.default, "fast");
        assert_eq!(reg.providers.len(), 2);
        let remote = reg
            .providers
            .iter()
            .find(|p| p.provider == "remote")
            .unwrap();
        assert_eq!(remote.default_model.as_deref(), Some("gpt-4o"));
        assert_eq!(remote.api_key.as_deref(), Some("sk-SECRET"));
    }

    /// A keyed provider built in code (a pub struct, so `from_json` is not the only
    /// door): the same local server, a key of the caller's choosing.
    fn keyed(key: &str) -> OpenAiConfig {
        OpenAiConfig {
            api_key: Some(key.to_string()),
            ..OpenAiConfig::ollama("llama3.1")
        }
    }

    #[test]
    fn a_key_is_sent_as_one_rfc6750_bearer_credential() {
        // Every character RFC 6750's b64token allows, then trailing `=`: the shapes
        // OpenAI (`sk-proj-…`), Anthropic (`sk-ant-api03-…`), Groq (`gsk_…`),
        // OpenRouter (`sk-or-v1-…`) and Gemini (`AIza…`) issue all fall inside it.
        let key = "sk-proj-Ab_9.x~y+z/0==";
        let mock = MockTransport::new(CANNED);
        let kernel = Kernel::new(Arc::new(space(Arc::clone(&mock) as _, keyed(key))));
        block_on(kernel.issue(ask("urn:llm:ollama:ask", "hi"), &Capability::root())).unwrap();
        let sent = mock.last.lock().unwrap().clone().unwrap();
        let auth: Vec<&str> = sent
            .headers
            .iter()
            .filter(|(k, _)| k.eq_ignore_ascii_case("authorization"))
            .map(|(_, v)| v.as_str())
            .collect();
        assert_eq!(auth, ["Bearer sk-proj-Ab_9.x~y+z/0=="]);
    }

    #[test]
    fn a_key_outside_b64token_is_refused_at_load_without_echoing_it() {
        // A CR/LF in a configured key used to go straight into the header value, so
        // a transport that does not police header bytes would send a second,
        // attacker-shaped header. A space or a quote breaks the credential too.
        for key in ["sk-a\\r\\nX-Injected: 1", "sk has space", "sk\\\"q", ""] {
            let json = format!(
                r#"{{ "default": "remote", "providers": {{
                    "remote": {{ "base_url": "https://api.example.com/v1",
                                 "model": "gpt-4o", "api_key": "{key}" }} }} }}"#
            );
            let err = Registry::from_json(&json).expect_err(key).to_string();
            assert!(err.contains("`remote`"), "names the provider: {err}");
            assert!(err.contains("bearer-token-syntax"), "names the rule: {err}");
            // The key itself never appears, in any spelling the parse produced.
            let parsed: String = serde_json::from_str(&format!("\"{key}\"")).unwrap();
            if !parsed.is_empty() {
                assert!(!err.contains(&parsed), "the key leaked: {err}");
            }
            for fragment in ["Injected", "has space", "sk\"q"] {
                assert!(
                    !err.contains(fragment),
                    "a fragment of the key leaked: {err}"
                );
            }
        }
    }

    #[test]
    fn a_bad_key_built_in_code_never_reaches_the_transport() {
        let secret = "sk-SECRET with\r\nX-Injected: 1";
        let mock = MockTransport::new(CANNED);
        let kernel = Kernel::new(Arc::new(space(Arc::clone(&mock) as _, keyed(secret))));
        for target in ["urn:llm:ollama:ask", "urn:llm:ollama:installed"] {
            let req = if target.ends_with(":ask") {
                ask(target, "hi")
            } else {
                Request::new(Verb::Source, Iri::parse(target).unwrap())
            };
            let err = block_on(kernel.issue(req, &Capability::root()))
                .expect_err(target)
                .to_string();
            assert!(err.contains("bearer-token-syntax"), "{target}: {err}");
            assert!(!err.contains("SECRET"), "{target}: the key leaked: {err}");
            assert!(
                mock.last.lock().unwrap().is_none(),
                "{target}: a request carrying the bad key was sent"
            );
        }
    }

    #[test]
    fn space_advertises_one_backend_per_provider() {
        let reg = Registry::from_json(TWO_PROVIDERS).unwrap();
        let patterns: Vec<String> = space(MockTransport::new(CANNED), reg)
            .entries()
            .unwrap()
            .into_iter()
            .map(|e| e.pattern)
            .collect();
        for expected in [
            "urn:llm:ask",
            "urn:llm:config",
            "urn:llm:fast:ask",
            "urn:llm:remote:ask",
            "urn:llm:fast:model",
            "urn:llm:remote:model",
        ] {
            assert!(patterns.iter().any(|p| p == expected), "missing {expected}");
        }
    }

    #[test]
    fn from_json_parses_caps() {
        let reg = Registry::from_json(TWO_PROVIDERS).unwrap();
        let fast = reg.providers.iter().find(|p| p.provider == "fast").unwrap();
        assert_eq!(fast.caps.context, Some(131072));
        assert_eq!(fast.caps.tools, Some(true));
        assert_eq!(fast.caps.cost.as_deref(), Some("local"));
        // caps are optional — `remote` declared none.
        let remote = reg
            .providers
            .iter()
            .find(|p| p.provider == "remote")
            .unwrap();
        assert_eq!(remote.caps.context, None);
    }

    fn issue(kernel: &Kernel, req: Request) -> Representation {
        block_on(kernel.issue(req, &Capability::root())).unwrap()
    }

    #[test]
    fn models_reports_the_annotated_inventory() {
        let reg = Registry::from_json(TWO_PROVIDERS).unwrap();
        let kernel = Kernel::new(Arc::new(space(MockTransport::new(CANNED), reg)));
        let out = issue(
            &kernel,
            Request::new(Verb::Source, Iri::parse("urn:llm:models").unwrap()),
        );
        let v: Value = serde_json::from_slice(&out.bytes).unwrap();
        assert_eq!(v["default"], "fast");
        assert_eq!(v["models"]["fast"]["backend"], "urn:llm:fast:ask");
        assert_eq!(v["models"]["fast"]["caps"]["context"], 131072);
        assert_eq!(v["models"]["remote"]["model"], "gpt-4o");
    }

    #[test]
    fn models_renders_the_trait_graph_as_turtle() {
        let reg = Registry::from_json(TWO_PROVIDERS).unwrap();
        let kernel = Kernel::new(Arc::new(space(MockTransport::new(CANNED), reg)));
        let out = issue(
            &kernel,
            Request::new(Verb::Source, Iri::parse("urn:llm:models").unwrap())
                .with_arg("as", ArgRef::Inline(b"text/turtle".to_vec())),
        );
        let ttl = String::from_utf8(out.bytes).unwrap();
        assert!(ttl.contains("<urn:llm:fast:ask> a ik:LlmBackend"));
        assert!(ttl.contains("ik:context 131072"));
        assert!(ttl.contains("ik:tools true"));
        assert!(ttl.contains("<urn:llm:ask> ik:routesTo <urn:llm:fast:ask>"));
    }

    /// Three providers with distinct trait profiles, for selection tests:
    /// fast = local text 128k · seer = local vision 32k · posh = premium vision+tools 128k.
    const SELECTABLE: &str = r#"{
        "default": "fast",
        "providers": {
            "fast": { "base_url": "http://localhost:11434/v1", "model": "llama3.2:3b",
                      "caps": { "context": 131072, "modalities": ["text"], "cost": "local", "vendor": "ollama" } },
            "seer": { "base_url": "http://localhost:11434/v1", "model": "llava:7b",
                      "caps": { "context": 32768, "modalities": ["text", "vision"], "cost": "local", "vendor": "ollama" } },
            "posh": { "base_url": "https://api.example.com/v1", "model": "gpt-4o", "api_key": "sk-S",
                      "caps": { "context": 131072, "modalities": ["text", "vision"], "tools": true, "cost": "premium", "vendor": "openai" } }
        }
    }"#;

    fn select_kernel(mock: Arc<MockTransport>) -> Kernel {
        let reg = Registry::from_json(SELECTABLE).unwrap();
        Kernel::new(Arc::new(space(mock, reg)))
    }

    fn selected(kernel: &Kernel, needs: &str) -> String {
        let out = issue(
            kernel,
            Request::new(Verb::Source, Iri::parse("urn:llm:select").unwrap())
                .with_arg("needs", ArgRef::Inline(needs.as_bytes().to_vec())),
        );
        String::from_utf8(out.bytes).unwrap()
    }

    #[test]
    fn select_picks_the_cheapest_that_fits() {
        let kernel = select_kernel(MockTransport::new(CANNED));
        // seer and posh both see; seer is local (cheaper) -> wins.
        assert_eq!(selected(&kernel, "vision"), "urn:llm:seer:ask");
        // only posh has tools + vision.
        assert_eq!(selected(&kernel, "vision, tools"), "urn:llm:posh:ask");
        // fast and posh have >=100k context; fast is local -> wins. (32k = 32768.)
        assert_eq!(selected(&kernel, "ctx>=100k"), "urn:llm:fast:ask");
        // seer fits 32k exactly and ties with fast on cost; smaller context wins.
        assert_eq!(
            selected(&kernel, "ctx>=32k, cost<=cheap"),
            "urn:llm:seer:ask"
        );
    }

    #[test]
    fn vendor_and_provider_constraints_apply() {
        let kernel = select_kernel(MockTransport::new(CANNED));
        // Governance: no openai. posh is excluded; among fast/seer (both local)
        // the smaller context wins.
        assert_eq!(selected(&kernel, "vendor!=openai"), "urn:llm:seer:ask");
        // ...and combined with a trait only posh has -> nothing fits.
        let none = block_on(
            kernel.issue(
                Request::new(Verb::Source, Iri::parse("urn:llm:select").unwrap())
                    .with_arg("needs", ArgRef::Inline(b"tools, vendor!=openai".to_vec())),
                &Capability::root(),
            ),
        );
        assert!(none.is_err(), "tools only exists at openai here");
        // Vendor inclusion and provider-name terms.
        assert_eq!(selected(&kernel, "vendor=openai"), "urn:llm:posh:ask");
        assert_eq!(selected(&kernel, "provider=fast"), "urn:llm:fast:ask");
        assert_eq!(
            selected(&kernel, "provider!=seer, vendor!=openai"),
            "urn:llm:fast:ask"
        );
    }

    #[test]
    fn an_undeclared_vendor_cannot_pass_a_vendor_exclusion() {
        // TWO_PROVIDERS' `remote` declares NO vendor: it must not pass
        // `vendor!=openai` — it might BE openai. (fast declares none either, so
        // nothing matches.)
        let reg = Registry::from_json(TWO_PROVIDERS).unwrap();
        let kernel = Kernel::new(Arc::new(space(MockTransport::new(CANNED), reg)));
        let none = block_on(
            kernel.issue(
                Request::new(Verb::Source, Iri::parse("urn:llm:select").unwrap())
                    .with_arg("needs", ArgRef::Inline(b"vendor!=openai".to_vec())),
                &Capability::root(),
            ),
        );
        assert!(none.is_err(), "undeclared vendor must fail the exclusion");
    }

    // ---- load shape (`batchAt`) --------------------------------------------

    /// Two local backends serving the same model, differing only in LOAD SHAPE.
    /// `ollama` serializes and declares nothing; `rapid` batches and declares the
    /// operator's measured crossover. `ollama` sorts FIRST in the registry (the
    /// map is a BTreeMap) and ties `rapid` on cost and context — so it wins every
    /// tie-break, and any selection that lands on `rapid` did so because the
    /// load-shape filter excluded `ollama`, not because of ordering luck.
    /// (Its declared vendor is `mock`, not `ollama`: a real `ollama` declaration
    /// is the opt-in to live `/api/show` discovery, which this test has no use
    /// for.)
    const FANOUT: &str = r#"{
        "default": "ollama",
        "providers": {
            "ollama": { "base_url": "http://localhost:11434/v1", "model": "qwen3:27b",
                        "caps": { "context": 32768, "modalities": ["text"], "cost": "local", "vendor": "mock" } },
            "rapid":  { "base_url": "http://localhost:8000/v1", "model": "qwen3-27b-mlx",
                        "caps": { "context": 32768, "modalities": ["text"], "cost": "local", "vendor": "mlx",
                                  "batchAt": 2 } }
        }
    }"#;

    /// Byte-for-byte `FANOUT` minus the `batchAt` declaration — the control for
    /// "additive and default-inert".
    const FANOUT_UNDECLARED: &str = r#"{
        "default": "ollama",
        "providers": {
            "ollama": { "base_url": "http://localhost:11434/v1", "model": "qwen3:27b",
                        "caps": { "context": 32768, "modalities": ["text"], "cost": "local", "vendor": "mock" } },
            "rapid":  { "base_url": "http://localhost:8000/v1", "model": "qwen3-27b-mlx",
                        "caps": { "context": 32768, "modalities": ["text"], "cost": "local", "vendor": "mlx" } }
        }
    }"#;

    fn kernel_for(json: &str) -> Kernel {
        let reg = Registry::from_json(json).unwrap();
        Kernel::new(Arc::new(space(MockTransport::new(CANNED), reg)))
    }

    fn select_fails(kernel: &Kernel, needs: &str) -> String {
        let out = block_on(
            kernel.issue(
                Request::new(Verb::Source, Iri::parse("urn:llm:select").unwrap())
                    .with_arg("needs", ArgRef::Inline(needs.as_bytes().to_vec())),
                &Capability::root(),
            ),
        );
        format!("{:?}", out.expect_err("expected no match"))
    }

    #[test]
    fn a_fanout_selects_the_backend_that_declared_it_batches() {
        let kernel = kernel_for(FANOUT);
        // Fanning out 10 ways: rapid's declared crossover (2) is at or below 10.
        assert_eq!(selected(&kernel, "batchAt<=10"), "urn:llm:rapid:ask");
        // At exactly the declared crossover it still qualifies (at-or-above).
        assert_eq!(selected(&kernel, "batchAt<=2"), "urn:llm:rapid:ask");
        // Composes with the existing grammar rather than replacing it.
        assert_eq!(
            selected(&kernel, "batchAt<=10, ctx>=32k, cost=local"),
            "urn:llm:rapid:ask"
        );
        // Below the declared crossover NOTHING qualifies — rapid did not claim
        // an advantage at width 1, and ollama claimed nothing at all. The caller
        // gets a loud no-match, not a silent single-request regression.
        let msg = select_fails(&kernel, "batchAt<=1");
        assert!(msg.contains("no configured backend satisfies"), "{msg}");
    }

    #[test]
    fn an_undeclared_load_shape_cannot_satisfy_a_fanout() {
        // Neither provider declares one: silence is not a claim to batch, so the
        // requirement fails rather than falling through to the registry's first
        // entry (the `vendor!=` precedent).
        let kernel = kernel_for(FANOUT_UNDECLARED);
        let msg = select_fails(&kernel, "batchAt<=10");
        assert!(msg.contains("no configured backend satisfies"), "{msg}");
        assert!(msg.contains("ollama"), "names what was available: {msg}");
    }

    /// The emitted literal's DATATYPE, not just its value.
    ///
    /// `ikigai-vocab` declares `ik:batchAt rdfs:range xsd:positiveInteger`, and
    /// the JSON-LD context is GENERATED from that range — so the JSON-LD face of
    /// this same graph coerces the number to `xsd:positiveInteger`. A bare
    /// Turtle integer is `xsd:integer`. Both are value-correct and the range
    /// assertion holds either way, so nothing about the graph is WRONG — but the
    /// two literals are not TERM-equal, and `urn:rdf:diff` between the two faces
    /// reports a difference that is not real. That is exactly the kind of fact
    /// that drifts in silence: a doc comment stating the shape of something
    /// leaving the process, with no test reading it.
    ///
    /// `ik:context` is the control. Its range is `xsd:integer`, which is what
    /// Turtle's bare-integer shorthand already means, so it stays bare — the
    /// asymmetry is deliberate, not an oversight in one of the two.
    #[test]
    fn the_turtle_face_tags_a_literal_whose_range_turtle_cannot_abbreviate() {
        let ttl = String::from_utf8(
            issue(
                &kernel_for(FANOUT),
                Request::new(Verb::Source, Iri::parse("urn:llm:models").unwrap())
                    .with_arg("as", ArgRef::Inline(b"text/turtle".to_vec())),
            )
            .bytes,
        )
        .unwrap();

        assert!(
            ttl.contains("@prefix xsd: <http://www.w3.org/2001/XMLSchema#> ."),
            "a tagged literal needs its prefix declared: {ttl}"
        );
        assert!(
            ttl.contains("ik:batchAt \"2\"^^xsd:positiveInteger"),
            "{ttl}"
        );
        assert!(
            !ttl.contains("ik:batchAt 2"),
            "a bare integer would serialize as xsd:integer: {ttl}"
        );
        // The control: a range Turtle's shorthand already produces.
        assert!(ttl.contains("ik:context 32768"), "{ttl}");
        assert!(
            !ttl.contains("ik:context \""),
            "xsd:integer needs no tag: {ttl}"
        );
    }

    #[test]
    fn declaring_a_load_shape_changes_nothing_that_did_not_ask_for_it() {
        // The two registries differ ONLY in the `batchAt` key. Every needs=
        // expression that predates it must resolve identically, and the facade's
        // default route must be untouched.
        let (with, without) = (kernel_for(FANOUT), kernel_for(FANOUT_UNDECLARED));
        for needs in [
            "cost=local",
            "ctx>=32k",
            "cost<=cheap",
            "vendor!=openai",
            "text, cost=local",
            "provider!=rapid",
        ] {
            let (a, b) = (selected(&with, needs), selected(&without, needs));
            assert_eq!(a, b, "`{needs}` must route the same either way");
        }
        // ...and the pre-existing tie-break still puts the undeclared backend
        // first, which is what makes the tests above meaningful.
        assert_eq!(selected(&with, "cost=local"), "urn:llm:ollama:ask");
    }

    #[test]
    fn the_inventory_reports_the_declared_load_shape() {
        let kernel = kernel_for(FANOUT);
        let out = issue(
            &kernel,
            Request::new(Verb::Source, Iri::parse("urn:llm:models").unwrap()),
        );
        let v: Value = serde_json::from_slice(&out.bytes).unwrap();
        assert_eq!(v["models"]["rapid"]["caps"]["batchAt"], 2);
        assert!(
            v["models"]["ollama"]["caps"]["batchAt"].is_null(),
            "an undeclared load shape reports as null, not as a number"
        );

        let ttl = String::from_utf8(
            issue(
                &kernel,
                Request::new(Verb::Source, Iri::parse("urn:llm:models").unwrap())
                    .with_arg("as", ArgRef::Inline(b"text/turtle".to_vec())),
            )
            .bytes,
        )
        .unwrap();
        assert!(
            ttl.contains("ik:batchAt \"2\"^^xsd:positiveInteger"),
            "{ttl}"
        );
        assert_eq!(
            ttl.matches("ik:batchAt").count(),
            1,
            "only rapid declared it"
        );

        // The selection detail carries it too, so a caller can see WHY it won.
        let detail = issue(
            &kernel,
            Request::new(Verb::Source, Iri::parse("urn:llm:select").unwrap())
                .with_arg("needs", ArgRef::Inline(b"batchAt<=10".to_vec()))
                .with_arg("as", ArgRef::Inline(b"application/json".to_vec())),
        );
        let v: Value = serde_json::from_slice(&detail.bytes).unwrap();
        assert_eq!(v["backend"], "urn:llm:rapid:ask");
        assert_eq!(v["batchAt"], 2);
    }

    #[test]
    fn a_malformed_load_shape_fails_loudly() {
        // Wrong TYPE: serde rejects the document (the config never loads at all,
        // rather than the trait quietly defaulting to absent).
        let wrong_type = Registry::from_json(
            r#"{ "default": "a", "providers": { "a": {
                 "base_url": "http://x/v1", "model": "m", "caps": { "batchAt": "lots" } } } }"#,
        );
        assert!(wrong_type.is_err(), "a non-numeric batchAt must not load");
        // Negative is the same door.
        assert!(Registry::from_json(
            r#"{ "default": "a", "providers": { "a": {
                 "base_url": "http://x/v1", "model": "m", "caps": { "batchAt": -1 } } } }"#
        )
        .is_err());
        // NONSENSE value: 0 parses as a number but is not a concurrency, and it
        // would match every possible fan-out width. Named, not defaulted.
        let zero = Registry::from_json(
            r#"{ "default": "a", "providers": { "a": {
                 "base_url": "http://x/v1", "model": "m", "caps": { "batchAt": 0 } } } }"#,
        );
        let msg = format!("{:?}", zero.expect_err("batchAt: 0 must not load"));
        assert!(msg.contains("provider `a`"), "names the provider: {msg}");
        assert!(msg.contains("smallest"), "{msg}");

        // And on the query side: a mistyped requirement errors rather than
        // mis-selecting. `>=` is the wrong direction for an operating point.
        let kernel = kernel_for(FANOUT);
        for bad in ["batchAt<=0", "batchAt<=some", "batchAt>=10", "batchAt=2"] {
            let msg = select_fails(&kernel, bad);
            assert!(
                !msg.contains("no configured backend satisfies"),
                "`{bad}` must be a GRAMMAR error, not a no-match: {msg}"
            );
        }
        // The snake_case spelling is accepted, so a shell-typed term works.
        assert_eq!(selected(&kernel, "batch_at<=10"), "urn:llm:rapid:ask");
    }

    #[test]
    fn a_server_cannot_advertise_its_own_load_shape() {
        // A discovering provider whose listing tries to assert `batchAt` — the
        // same laundering `vendor` is protected from. There is no field for it
        // in the discovered profile, and the merge never reads one.
        let listing = r#"{"data":[{"id":"m","context_window":4096,"batchAt":1}]}"#;
        let reg = Registry::from_json(
            r#"{ "default": "s", "providers": { "s": { "base_url": "http://localhost:8000/v1" } } }"#,
        )
        .unwrap();
        let kernel = Kernel::new(Arc::new(space(MockTransport::new(listing), reg)));
        let out = issue(
            &kernel,
            Request::new(Verb::Source, Iri::parse("urn:llm:models").unwrap()),
        );
        let v: Value = serde_json::from_slice(&out.bytes).unwrap();
        // The listing's genuine capability fact WAS discovered...
        assert_eq!(v["models"]["s"]["caps"]["context"], 4096);
        // ...and its self-asserted load shape was not.
        assert!(v["models"]["s"]["caps"]["batchAt"].is_null());
    }

    #[test]
    fn an_annotation_may_declare_a_load_shape() {
        // Annotations are operator-authored, which is the provenance this trait
        // requires — so unlike a server, the alignment graph may set and correct
        // it, and an override is reported rather than silent.
        let mut reg = Registry::from_json(FANOUT).unwrap();
        let conflicts = reg.apply_annotations(&[
            ("urn:llm:ollama:ask", "ik:batchAt", "8"),
            ("rapid", "https://ikigai-rs.dev/ns#batchAt", "3"),
        ]);
        let by = |name: &str| {
            reg.providers
                .iter()
                .find(|p| p.provider == name)
                .unwrap()
                .caps
                .batch_at
        };
        assert_eq!(by("ollama"), Some(8), "filled a gap");
        assert_eq!(by("rapid"), Some(3), "overrode the declared 2");
        assert_eq!(
            conflicts.len(),
            1,
            "the override is reported: {conflicts:?}"
        );
        assert_eq!(conflicts[0].trait_name, "batchAt");
        assert_eq!(conflicts[0].declared, "2");
    }

    #[test]
    fn select_reports_no_match_and_bad_terms_clearly() {
        let kernel = select_kernel(MockTransport::new(CANNED));
        let no_match = block_on(
            kernel.issue(
                Request::new(Verb::Source, Iri::parse("urn:llm:select").unwrap())
                    .with_arg("needs", ArgRef::Inline(b"audio".to_vec())),
                &Capability::root(),
            ),
        );
        let msg = format!("{:?}", no_match.unwrap_err());
        assert!(msg.contains("no configured backend satisfies"), "{msg}");
        assert!(msg.contains("fast"), "lists providers: {msg}");

        let bad_term = block_on(
            kernel.issue(
                Request::new(Verb::Source, Iri::parse("urn:llm:select").unwrap())
                    .with_arg("needs", ArgRef::Inline(b"speed>=9".to_vec())),
                &Capability::root(),
            ),
        );
        assert!(
            bad_term.is_err(),
            "unknown trait must error, not mis-select"
        );
    }

    #[test]
    fn select_as_json_returns_the_detail() {
        let kernel = select_kernel(MockTransport::new(CANNED));
        let out = issue(
            &kernel,
            Request::new(Verb::Source, Iri::parse("urn:llm:select").unwrap())
                .with_arg("needs", ArgRef::Inline(b"vision".to_vec()))
                .with_arg("as", ArgRef::Inline(b"application/json".to_vec())),
        );
        let v: Value = serde_json::from_slice(&out.bytes).unwrap();
        assert_eq!(v["backend"], "urn:llm:seer:ask");
        assert_eq!(v["model"], "llava:7b");
    }

    #[test]
    fn the_facade_routes_by_needs() {
        let mock = MockTransport::new(CANNED);
        let kernel = select_kernel(Arc::clone(&mock));
        let out = issue(
            &kernel,
            ask("urn:llm:ask", "hi").with_arg("needs", ArgRef::Inline(b"vision".to_vec())),
        );
        assert_eq!(out.bytes, b"Hello there!");
        // the request went to seer's backend: the posted payload names its model.
        let sent = mock.last.lock().unwrap().take().unwrap();
        let body = String::from_utf8(sent.body).unwrap();
        assert!(body.contains("llava:7b"), "routed to seer: {body}");
    }

    /// What Ollama's native `/api/show` answers for a 3B tool-capable model.
    const SHOW: &str = r#"{"details":{"parameter_size":"3.2B"},"model_info":{"llama.context_length":131072},"capabilities":["completion","tools"]}"#;

    #[test]
    fn discovery_fills_gaps_and_declared_wins() {
        // Declared: vendor ollama + cost local + context 999 — nothing else.
        let reg = Registry::from_json(
            r#"{ "default": "o", "providers": { "o": {
                "base_url": "http://localhost:11434/v1", "model": "llama3.2:3b",
                "caps": { "vendor": "ollama", "cost": "local", "context": 999 } } } }"#,
        )
        .unwrap();
        let kernel = Kernel::new(Arc::new(space(MockTransport::new(SHOW), reg)));
        let out = issue(
            &kernel,
            Request::new(Verb::Source, Iri::parse("urn:llm:models").unwrap()),
        );
        let v: Value = serde_json::from_slice(&out.bytes).unwrap();
        let caps = &v["models"]["o"]["caps"];
        assert_eq!(
            caps["context"], 999,
            "declared context wins over discovered"
        );
        assert_eq!(caps["tools"], true, "tools discovered from /api/show");
        assert_eq!(caps["params"], "3.2B", "params discovered");
        assert_eq!(caps["cost"], "local", "declared cost untouched");
    }

    #[test]
    fn discovery_only_probes_declared_ollama_vendors() {
        // No vendor declared -> no /api/show probe is ever sent.
        let reg = Registry::from_json(
            r#"{ "default": "x", "providers": { "x": {
                "base_url": "http://localhost:8000/v1", "model": "m" } } }"#,
        )
        .unwrap();
        let mock = MockTransport::new(SHOW);
        let transport: Arc<dyn HttpTransport> = mock.clone();
        let kernel = Kernel::new(Arc::new(space(transport, reg)));
        let _ = issue(
            &kernel,
            Request::new(Verb::Source, Iri::parse("urn:llm:models").unwrap()),
        );
        assert!(
            mock.last.lock().unwrap().is_none(),
            "an unknown vendor must not be probed"
        );
    }

    #[test]
    fn discovery_failure_degrades_to_declared() {
        let kernel = Kernel::new(Arc::new(space(
            Arc::new(DownTransport),
            OpenAiConfig::ollama("llama3.2:3b"),
        )));
        let out = issue(
            &kernel,
            Request::new(Verb::Source, Iri::parse("urn:llm:models").unwrap()),
        );
        let v: Value = serde_json::from_slice(&out.bytes).unwrap();
        assert_eq!(v["models"]["ollama"]["caps"]["cost"], "local");
    }

    #[test]
    fn selection_reasons_over_discovered_traits() {
        // `tools` is NOT declared — only discovery (/api/show) knows it.
        let reg = Registry::from_json(
            r#"{ "default": "o", "providers": { "o": {
                "base_url": "http://localhost:11434/v1", "model": "llama3.2:3b",
                "caps": { "vendor": "ollama" } } } }"#,
        )
        .unwrap();
        let kernel = Kernel::new(Arc::new(space(MockTransport::new(SHOW), reg)));
        assert_eq!(selected(&kernel, "tools"), "urn:llm:o:ask");
    }

    #[test]
    fn annotations_fill_gaps_and_override_with_conflicts() {
        let mut reg = Registry::from_json(TWO_PROVIDERS).unwrap();
        let conflicts = reg.apply_annotations(&[
            // gap-fill on `remote` (no vendor declared) — full trait-graph forms
            (
                "urn:llm:remote:ask",
                "https://ikigai-rs.dev/ns#vendor",
                "openai",
            ),
            // override on `fast` (declared 131072) — bare forms work too
            ("fast", "context", "32768"),
            // modality unions in, never conflicts
            ("fast", "ik:modality", "vision"),
            // unknown subject: ignored
            ("urn:llm:nobody:ask", "vendor", "acme"),
        ]);
        assert_eq!(
            conflicts,
            vec![AnnotationConflict {
                provider: "fast".to_string(),
                trait_name: "context".to_string(),
                declared: "131072".to_string(),
                annotated: "32768".to_string(),
            }]
        );
        let fast = reg.providers.iter().find(|p| p.provider == "fast").unwrap();
        assert_eq!(fast.caps.context, Some(32768), "annotation overrode");
        assert!(fast.caps.modalities.contains(&"vision".to_string()));
        let remote = reg
            .providers
            .iter()
            .find(|p| p.provider == "remote")
            .unwrap();
        assert_eq!(remote.caps.vendor.as_deref(), Some("openai"), "gap filled");
    }

    /// A transport that answers from a scripted queue (and logs every request)
    /// — for flows that make several calls, like the default-model fallback.
    struct QueueTransport {
        responses: Mutex<std::collections::VecDeque<HttpResponse>>,
        log: Mutex<Vec<HttpRequest>>,
    }

    impl QueueTransport {
        fn new(responses: Vec<(u16, &str)>) -> Arc<Self> {
            Arc::new(QueueTransport {
                responses: Mutex::new(
                    responses
                        .into_iter()
                        .map(|(status, body)| HttpResponse {
                            status,
                            headers: vec![],
                            body: body.as_bytes().to_vec().into(),
                        })
                        .collect(),
                ),
                log: Mutex::new(Vec::new()),
            })
        }
    }

    #[async_trait]
    impl HttpTransport for QueueTransport {
        async fn send(&self, request: HttpRequest) -> std::result::Result<HttpResponse, String> {
            self.log.lock().unwrap().push(request);
            self.responses
                .lock()
                .unwrap()
                .pop_front()
                .ok_or_else(|| "queue exhausted".to_string())
        }
    }

    const NOT_FOUND: &str = r#"{"error":{"message":"model "ghost" not found, try pulling it first","type":"api_error"}}"#;
    const INSTALLED: &str = r#"{"object":"list","data":[{"id":"real:latest"},{"id":"other:7b"}]}"#;
    const TAGS: &str = r#"{"models":[{"name":"big:latest","size":23900000000},{"name":"small:3b","size":2000000000}]}"#;
    const SHOW_EMBED: &str = r#"{"capabilities":["embedding"]}"#;
    const SHOW_CHAT: &str = r#"{"capabilities":["completion","tools"]}"#;

    #[test]
    fn a_missing_default_model_falls_back_to_whats_installed() {
        // The configured default ("ghost") isn't on this machine's server — the
        // demo-moved-hosts case. Expect: 404 -> list installed (native tags for
        // an ollama vendor, capabilities via /api/show smallest-first) -> retry
        // with the smallest CHAT-CAPABLE model. small:3b sorts first but is an
        // embedder — it must be passed over, not asked to chat.
        let mock = QueueTransport::new(vec![
            (404, NOT_FOUND),
            (200, TAGS),
            (200, SHOW_EMBED), // small:3b
            (200, SHOW_CHAT),  // big:latest
            (200, CANNED),
        ]);
        let mut config = OpenAiConfig::ollama("ghost");
        config.provider = "o".to_string();
        let transport: Arc<dyn HttpTransport> = mock.clone();
        let kernel = Kernel::new(Arc::new(space(transport, config)));
        let out = issue(&kernel, ask("urn:llm:o:ask", "hi"));
        assert_eq!(out.bytes, b"Hello there!");
        let log = mock.log.lock().unwrap();
        assert_eq!(log.len(), 5, "chat, list, show x2, retry");
        assert!(log[1].url.ends_with("/api/tags"), "listed via native tags");
        assert!(log[2].url.ends_with("/api/show"), "capabilities probed");
        let retry = String::from_utf8_lossy(&log[4].body).to_string();
        assert!(
            retry.contains("big:latest"),
            "retried with the smallest chat-capable model, not the embedder: {retry}"
        );
    }

    #[test]
    fn supports_filters_out_models_that_cannot_chat() {
        // The selection seam the jury demo rides: supports=completion drops the
        // embedder even though it sorts first (smallest).
        let mock = QueueTransport::new(vec![(200, TAGS), (200, SHOW_EMBED), (200, SHOW_CHAT)]);
        let transport: Arc<dyn HttpTransport> = mock.clone();
        let kernel = Kernel::new(Arc::new(space(transport, OpenAiConfig::ollama("llama3.1"))));
        let out = issue(
            &kernel,
            Request::new(
                Verb::Source,
                Iri::parse("urn:llm:ollama:installed").unwrap(),
            )
            .with_arg("supports", ArgRef::Inline(b"completion".to_vec())),
        );
        assert_eq!(out.bytes, b"big:latest");
    }

    #[test]
    fn unknown_capabilities_pass_the_supports_filter() {
        // The OpenAI-compat listing reports no capabilities: supports= must not
        // empty the list (no facts, no policy).
        let mock = MockTransport::new(INSTALLED);
        let kernel = kernel_with(mock);
        let out = issue(
            &kernel,
            Request::new(
                Verb::Source,
                Iri::parse("urn:llm:ollama:installed").unwrap(),
            )
            .with_arg("supports", ArgRef::Inline(b"completion".to_vec())),
        );
        assert_eq!(out.bytes, b"real:latest\nother:7b");
    }

    #[test]
    fn installed_is_smallest_first_with_sizes() {
        // /api/tags lists big first; the resource orders smallest-first, and the
        // json face carries the sizes hosts use for co-load budgeting.
        let mock = MockTransport::new(TAGS);
        let kernel = kernel_with(mock);
        let out = issue(
            &kernel,
            Request::new(
                Verb::Source,
                Iri::parse("urn:llm:ollama:installed").unwrap(),
            ),
        );
        assert_eq!(out.bytes, b"small:3b\nbig:latest");
        let json = issue(
            &kernel,
            Request::new(
                Verb::Source,
                Iri::parse("urn:llm:ollama:installed").unwrap(),
            )
            .with_arg("as", ArgRef::Inline(b"application/json".to_vec())),
        );
        let v: Value = serde_json::from_slice(&json.bytes).unwrap();
        assert_eq!(v[0]["model"], "small:3b");
        assert_eq!(v[0]["size"], 2000000000u64);
        assert_eq!(v[1]["model"], "big:latest");
        // MockTransport answers /api/show with the tags body — no capabilities
        // key — so the json face reports unknown as an empty array.
        assert_eq!(v[0]["capabilities"], json!([]));
    }

    #[test]
    fn an_explicit_model_is_never_substituted() {
        // model= was NAMED: a 404 must surface, not silently switch models.
        let mock = QueueTransport::new(vec![(404, NOT_FOUND)]);
        let transport: Arc<dyn HttpTransport> = mock.clone();
        let kernel = Kernel::new(Arc::new(space(transport, OpenAiConfig::ollama("llama3.1"))));
        let denied = block_on(kernel.issue(
            ask("urn:llm:ollama:ask", "hi").with_arg("model", ArgRef::Inline(b"ghost".to_vec())),
            &Capability::root(),
        ));
        assert!(denied.is_err(), "explicit model + 404 must error");
        assert_eq!(mock.log.lock().unwrap().len(), 1, "no fallback attempted");
    }

    #[test]
    fn installed_lists_the_servers_models() {
        let mock = MockTransport::new(INSTALLED);
        let kernel = kernel_with(mock);
        let out = issue(
            &kernel,
            Request::new(
                Verb::Source,
                Iri::parse("urn:llm:ollama:installed").unwrap(),
            ),
        );
        assert_eq!(out.bytes, b"real:latest\nother:7b");
    }

    /// The transport's failure is a string, so a timeout is recognized by its
    /// words, in each spelling a host transport uses, and never by the URL's.
    #[test]
    fn a_transport_failure_is_typed_by_its_words_not_its_url() {
        let url = "http://timeout.example:8000/v1/chat/completions";
        for said in [
            "Network Error: timed out reading response",  // ureq
            "error sending request: operation timed out", // reqwest
            "TimeoutError: signal timed out",             // fetch + AbortSignal.timeout
            "connect timeout",
        ] {
            let err = transport_failure(&format!("{url}: {said}"), url);
            assert!(matches!(err, Error::Timeout(_)), "{said}: {err:?}");
        }
        for said in [
            "Connection Failed: Connect error: Connection refused (os error 61)",
            "Dns Failed: resolve dns name",
            "TypeError: Failed to fetch",
        ] {
            let err = transport_failure(&format!("{url}: {said}"), url);
            assert!(matches!(err, Error::Unavailable(_)), "{said}: {err:?}");
            assert!(err.is_transient());
        }
    }

    /// A transport whose server is unreachable — every send fails.
    struct DownTransport;

    #[async_trait]
    impl HttpTransport for DownTransport {
        async fn send(&self, _r: HttpRequest) -> std::result::Result<HttpResponse, String> {
            Err("connection refused".to_string())
        }
    }

    #[test]
    fn up_is_true_when_the_provider_answers() {
        let mock = MockTransport::new("{}");
        let kernel = kernel_with(Arc::clone(&mock));
        let out = issue(
            &kernel,
            Request::new(Verb::Source, Iri::parse("urn:llm:ollama:up").unwrap()),
        );
        assert_eq!(out.bytes, b"true");
        // and the ping was the cheap models listing, not a completion
        let pinged = mock.last.lock().unwrap().clone().unwrap();
        assert_eq!(pinged.url, "http://localhost:11434/v1/models");
        assert_eq!(pinged.method, Method::Get);
    }

    #[test]
    fn up_is_false_when_the_provider_is_unreachable() {
        let kernel = Kernel::new(Arc::new(space(
            Arc::new(DownTransport),
            OpenAiConfig::ollama("llama3.1"),
        )));
        let out = issue(
            &kernel,
            Request::new(Verb::Source, Iri::parse("urn:llm:ollama:up").unwrap()),
        );
        assert_eq!(out.bytes, b"false");
    }

    #[test]
    fn model_reports_the_configured_id_verbatim() {
        // The identity face is a pure config read: it must answer with the
        // provider's default_model EXACTLY (no trailing newline, no quoting),
        // reach no network (DownTransport), need no net capability, and be
        // cacheable on the same grounds as urn:llm:config (registry loads at
        // host start; a restart is the only thing that changes it).
        let reg = Registry::from_json(TWO_PROVIDERS).unwrap();
        let kernel = Kernel::new(Arc::new(space(Arc::new(DownTransport), reg)));
        let no_caps = Capability::root().attenuate(Vec::<String>::new());
        let out = block_on(kernel.issue(
            Request::new(Verb::Source, Iri::parse("urn:llm:fast:model").unwrap()),
            &no_caps,
        ))
        .unwrap();
        assert_eq!(out.bytes, b"llama3.2:3b");
        assert_eq!(out.repr_type.canonical(), "text/plain;charset=utf-8");
        assert_eq!(
            out.expiry,
            ikigai_core::Expiry::Never,
            "config-derived: cacheable like urn:llm:config"
        );
        let remote = block_on(kernel.issue(
            Request::new(Verb::Source, Iri::parse("urn:llm:remote:model").unwrap()),
            &no_caps,
        ))
        .unwrap();
        assert_eq!(remote.bytes, b"gpt-4o");
    }

    // ---- a provider names the SERVER, the server names the model ------------

    /// What Brian's `rapid-mlx` really answers on `GET /v1/models` (trimmed to
    /// the fields we read). Note TWO entries for ONE set of weights — the
    /// canonical id and a lowercase alias — so "more than one model served" is
    /// the live case, not a hypothetical.
    const RAPID_MODELS: &str = r#"{"object":"list","data":[
        {"id":"mlx-community/Qwen3.8-27B-4bit","object":"model","owned_by":"rapid-mlx",
         "modality":"text","context_window":262144,"capabilities":["text","tools"]},
        {"id":"qwen3.8-27b-4bit","object":"model","owned_by":"rapid-mlx",
         "modality":"text","context_window":262144,"capabilities":["text","tools"]}]}"#;

    const CANONICAL: &str = "mlx-community/Qwen3.8-27B-4bit";

    /// A provider that pins nothing: `{ "base_url": … }`, governance only.
    const DISCOVERING: &str = r#"{ "default": "rapid", "providers": { "rapid": {
        "base_url": "http://localhost:8000/v1" } } }"#;

    fn registry_of(json: &str) -> Registry {
        Registry::from_json(json).unwrap()
    }

    #[test]
    fn from_json_accepts_an_entry_that_names_only_the_server() {
        let reg = registry_of(DISCOVERING);
        let rapid = reg
            .providers
            .iter()
            .find(|p| p.provider == "rapid")
            .unwrap();
        assert_eq!(rapid.default_model, None, "no model pinned");
        // ...and one that DOES pin a model still parses it verbatim.
        let pinned = registry_of(TWO_PROVIDERS);
        assert_eq!(
            pinned.providers[0].default_model.as_deref(),
            Some("llama3.2:3b")
        );
    }

    #[test]
    fn an_unpinned_provider_discovers_its_model_and_answers() {
        // GET the listing, then chat with what came back. Two models are served
        // (canonical + alias); the ordering rule resolves it rather than erroring.
        let mock = QueueTransport::new(vec![(200, RAPID_MODELS), (200, CANNED)]);
        let transport: Arc<dyn HttpTransport> = mock.clone();
        let kernel = Kernel::new(Arc::new(space(transport, registry_of(DISCOVERING))));
        let out = issue(&kernel, ask("urn:llm:rapid:ask", "hi"));
        assert_eq!(out.bytes, b"Hello there!");

        let log = mock.log.lock().unwrap();
        assert_eq!(log.len(), 2, "one probe, one chat");
        assert_eq!(log[0].method, Method::Get);
        assert_eq!(log[0].url, "http://localhost:8000/v1/models");
        let body: Value = serde_json::from_slice(&log[1].body).unwrap();
        assert_eq!(body["model"], CANONICAL, "the discovered id, not a guess");
    }

    #[test]
    fn discovery_fills_capability_but_declared_values_win() {
        // The provider declares governance AND a context it wants to keep.
        let reg = registry_of(
            r#"{ "default": "rapid", "providers": { "rapid": {
                "base_url": "http://localhost:8000/v1",
                "caps": { "cost": "local", "vendor": "mlx", "context": 4096 } } } }"#,
        );
        let kernel = Kernel::new(Arc::new(space(MockTransport::new(RAPID_MODELS), reg)));
        let out = issue(
            &kernel,
            Request::new(Verb::Source, Iri::parse("urn:llm:models").unwrap()),
        );
        let v: Value = serde_json::from_slice(&out.bytes).unwrap();
        let entry = &v["models"]["rapid"];
        assert_eq!(entry["model"], CANONICAL, "the model is discovered");
        assert_eq!(
            entry["caps"]["tools"], true,
            "tools discovered from listing"
        );
        assert_eq!(
            entry["caps"]["modalities"][0], "text",
            "modality discovered"
        );
        assert_eq!(
            entry["caps"]["context"], 4096,
            "a DECLARED context wins over the server's 262144"
        );
        assert_eq!(entry["caps"]["vendor"], "mlx", "declared vendor stands");
        assert_eq!(entry["caps"]["cost"], "local", "declared cost stands");
    }

    #[test]
    fn a_server_cannot_launder_itself_past_a_governance_exclusion() {
        // rapid-mlx self-reports `owned_by: "rapid-mlx"`, and the provider
        // declared no vendor. Governance is NOT discoverable: vendor stays
        // unstated, so `vendor!=openai` still fails it (it might BE openai).
        let kernel = Kernel::new(Arc::new(space(
            MockTransport::new(RAPID_MODELS),
            registry_of(DISCOVERING),
        )));
        let out = issue(
            &kernel,
            Request::new(Verb::Source, Iri::parse("urn:llm:models").unwrap()),
        );
        let v: Value = serde_json::from_slice(&out.bytes).unwrap();
        assert_eq!(v["models"]["rapid"]["caps"]["vendor"], Value::Null);
        assert_eq!(v["models"]["rapid"]["caps"]["cost"], Value::Null);
        // ...while the capability it DID advertise is there to route on.
        assert_eq!(v["models"]["rapid"]["caps"]["context"], 262144);

        let laundered = block_on(
            kernel.issue(
                Request::new(Verb::Source, Iri::parse("urn:llm:select").unwrap())
                    .with_arg("needs", ArgRef::Inline(b"vendor!=openai".to_vec())),
                &Capability::root(),
            ),
        );
        assert!(
            laundered.is_err(),
            "a self-reported owner must not satisfy a vendor exclusion"
        );
    }

    #[test]
    fn an_explicit_model_beats_discovery_and_probes_nothing() {
        // Naming a model is never a request to go looking for one.
        let mock = QueueTransport::new(vec![(200, CANNED)]);
        let transport: Arc<dyn HttpTransport> = mock.clone();
        let kernel = Kernel::new(Arc::new(space(transport, registry_of(DISCOVERING))));
        let out = issue(
            &kernel,
            ask("urn:llm:rapid:ask", "hi").with_arg("model", ArgRef::Inline(b"named:7b".to_vec())),
        );
        assert_eq!(out.bytes, b"Hello there!");
        let log = mock.log.lock().unwrap();
        assert_eq!(log.len(), 1, "no probe: the caller named the model");
        let body: Value = serde_json::from_slice(&log[0].body).unwrap();
        assert_eq!(body["model"], "named:7b");
    }

    #[test]
    fn a_down_backend_names_the_base_url_and_substitutes_nothing() {
        let kernel = Kernel::new(Arc::new(space(
            Arc::new(DownTransport),
            registry_of(DISCOVERING),
        )));
        for iri in ["urn:llm:rapid:ask", "urn:llm:rapid:model"] {
            let failed = block_on(kernel.issue(ask(iri, "hi"), &Capability::root()));
            let msg = format!("{:?}", failed.unwrap_err());
            assert!(msg.contains("could not discover a model"), "{msg}");
            assert!(
                msg.contains("http://localhost:8000/v1"),
                "the error names the base_url: {msg}"
            );
        }
    }

    #[test]
    fn discovery_keeps_the_smallest_chat_capable_first_rule() {
        // An unpinned provider pointed at Ollama: native tags list big first,
        // the ordering rule sorts smallest-first, and the embedder that sorts
        // ahead of everything is passed over — the same rule the 404 fallback
        // uses, not a second one.
        let mock = QueueTransport::new(vec![
            (200, TAGS),
            (200, SHOW_EMBED), // small:3b
            (200, SHOW_CHAT),  // big:latest
            (200, CANNED),
        ]);
        let reg = registry_of(
            r#"{ "default": "any", "providers": { "any": {
                "base_url": "http://localhost:11434/v1",
                "caps": { "vendor": "ollama", "cost": "local" } } } }"#,
        );
        let transport: Arc<dyn HttpTransport> = mock.clone();
        let kernel = Kernel::new(Arc::new(space(transport, reg)));
        let out = issue(&kernel, ask("urn:llm:any:ask", "hi"));
        assert_eq!(out.bytes, b"Hello there!");
        let log = mock.log.lock().unwrap();
        let chat: Value = serde_json::from_slice(&log[3].body).unwrap();
        assert_eq!(chat["model"], "big:latest", "the embedder cannot chat");
    }

    #[test]
    fn the_identity_face_answers_from_config_or_from_the_server() {
        // PINNED: no network (DownTransport), no capability, permanently
        // cacheable, byte-identical to before. browse keys explain-archive
        // version tags on this — a changed id re-derives every explanation.
        let pinned = Kernel::new(Arc::new(space(
            Arc::new(DownTransport),
            registry_of(TWO_PROVIDERS),
        )));
        let no_caps = Capability::root().attenuate(Vec::<String>::new());
        let out = block_on(pinned.issue(
            Request::new(Verb::Source, Iri::parse("urn:llm:fast:model").unwrap()),
            &no_caps,
        ))
        .unwrap();
        assert_eq!(out.bytes, b"llama3.2:3b");
        assert_eq!(out.expiry, ikigai_core::Expiry::Never);

        // DISCOVERING: the discovered id is the only honest answer, it costs a
        // probe, and it is a LIVE fact — cacheing it would restore the staleness
        // discovery exists to remove.
        let mock = MockTransport::new(RAPID_MODELS);
        let discovering = Kernel::new(Arc::new(space(mock, registry_of(DISCOVERING))));
        let live = issue(
            &discovering,
            Request::new(Verb::Source, Iri::parse("urn:llm:rapid:model").unwrap()),
        );
        assert_eq!(String::from_utf8(live.bytes).unwrap(), CANONICAL);
        assert_eq!(live.expiry, ikigai_core::Expiry::Always, "uncacheable");

        // ...and it is capability-gated, because it reaches the network.
        let denied = block_on(discovering.issue(
            Request::new(Verb::Source, Iri::parse("urn:llm:rapid:model").unwrap()),
            &no_caps,
        ));
        assert!(denied.is_err(), "a probing :model needs urn:cap:net");
    }

    #[test]
    fn only_the_probing_identity_face_declares_the_net_capability() {
        // Declared = enforced, both directions: the config read must not
        // over-offer, the probe must not under-declare.
        let mock = MockTransport::new(CANNED);
        let pinned = ModelEndpoint::new(OpenAiConfig::ollama("llama3.1"), Arc::clone(&mock) as _);
        let discovering = ModelEndpoint::new(
            OpenAiConfig::discovering("rapid", "http://localhost:8000/v1"),
            Arc::clone(&mock) as _,
        );
        assert!(!pinned.describe().requires.iter().any(|c| c == CAP_NET));
        assert!(discovering.describe().requires.iter().any(|c| c == CAP_NET));
    }

    #[test]
    fn config_derived_resources_are_cacheable_only_when_no_server_was_asked() {
        // This test used to assert that SELECTABLE caches its inventory and
        // selections for ever, because every provider in it pins a model. But
        // two of them declare `vendor: "ollama"`, and that declaration opts into
        // a live `/api/show` probe on every resolve: the answer was a live fact
        // marked permanent (ledger #884). What decides cacheability is whether a
        // server was ASKED, not whether a model was pinned.
        fn expiry(kernel: &Kernel, iri: &str, needs: Option<&str>, cap: &Capability) -> Expiry {
            let mut req = Request::new(Verb::Source, Iri::parse(iri).unwrap());
            if let Some(needs) = needs {
                req = req.with_arg("needs", ArgRef::Inline(needs.as_bytes().to_vec()));
            }
            block_on(kernel.issue(req, cap)).unwrap().expiry
        }
        use ikigai_core::Expiry;
        let reads = [("urn:llm:models", None), ("urn:llm:select", Some("text"))];

        // Pinned, and no provider opts into discovery: config in, cacheable out.
        let quiet = kernel_for(FANOUT);
        for (iri, needs) in reads {
            assert_eq!(
                expiry(&quiet, iri, needs, &Capability::root()),
                Expiry::Never,
                "{iri} asked no server"
            );
        }

        // Pinned, but declared ollama vendors are probed: live.
        let probing = select_kernel(MockTransport::new(SHOW));
        for (iri, needs) in reads {
            assert_eq!(
                expiry(&probing, iri, needs, &Capability::root()),
                Expiry::Always,
                "{iri} asked /api/show"
            );
        }
        // ...unless the capability cannot reach the probed host, in which case
        // nothing was asked and the answer is config and capability alone.
        let remote_only = Capability::scoped(["urn:cap:net:api.example.com".to_string()]);
        for (iri, needs) in reads {
            assert_eq!(
                expiry(&probing, iri, needs, &remote_only),
                Expiry::Never,
                "{iri} under a grant that reaches no ollama host"
            );
        }

        // One discovering provider makes the inventory a live fact.
        let live = Kernel::new(Arc::new(space(
            MockTransport::new(RAPID_MODELS),
            registry_of(DISCOVERING),
        )));
        assert_eq!(
            expiry(&live, "urn:llm:models", None, &Capability::root()),
            Expiry::Always,
            "discovery must not be cached"
        );
    }

    #[test]
    fn config_resource_reports_providers_with_keys_redacted() {
        let reg = Registry::from_json(TWO_PROVIDERS).unwrap();
        let kernel = Kernel::new(Arc::new(space(MockTransport::new(CANNED), reg)));
        let out = block_on(kernel.issue(
            Request::new(Verb::Source, Iri::parse("urn:llm:config").unwrap()),
            &Capability::root(),
        ))
        .unwrap();
        let v: Value = serde_json::from_slice(&out.bytes).unwrap();
        assert_eq!(v["default"], "fast");
        assert_eq!(v["providers"]["remote"]["api_key"], "***");
        assert_eq!(v["providers"]["fast"]["api_key"], Value::Null);
        assert!(
            !String::from_utf8_lossy(&out.bytes).contains("sk-SECRET"),
            "the real key must never appear"
        );
    }

    /// A credential a server wrote in its JSON-escaped spelling (a reason that
    /// quotes a JSON document) is cut too, and so is a password echoed without
    /// its user.
    #[test]
    fn error_detail_cuts_escaped_credentials_and_a_bare_password() {
        let config = OpenAiConfig {
            base_url: r#"http://u:p\w"d@localhost/v1"#.into(),
            ..OpenAiConfig::ollama("m")
        };
        let headers = vec![("Authorization".to_string(), "Bearer tok-123".to_string())];
        let secrets = provider_credentials(&config, &headers);
        assert_eq!(
            secrets,
            ["Bearer tok-123", "tok-123", r#"u:p\w"d"#, r#"p\w"d"#]
        );
        let message = r#"sent {"url":"http://u:p\\w\"d@localhost"} and p\w"d, tok-123"#;
        let reply = Reply {
            status: 401,
            headers: Vec::new(),
            body: json!({ "error": { "message": message } })
                .to_string()
                .into_bytes(),
            body_unread: false,
        };
        assert_eq!(
            error_detail(&reply, &[], &secrets),
            r#"sent {"url":"http://[credential]@localhost"} and [credential], [credential]"#
        );
    }
}
