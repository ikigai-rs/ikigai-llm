//! The module recipe as one test: `ikigai-conformance` walks every endpoint
//! [`ikigai_llm::space`] binds and reports every violation at once.
//!
//! ## The fixture kernel: a loopback stub speaking Ollama's API
//!
//! Every backend action reaches an inference server, and CI has none. So
//! [`Stub`] is an HTTP/1.1 listener on `127.0.0.1` at an ephemeral port that
//! answers the five routes this module speaks — the OpenAI-compatible
//! `POST /v1/chat/completions` and `GET /v1/models`, and Ollama's native
//! `GET /api/tags`, `POST /api/show` and `POST /api/embed` — with a canned
//! model, `tiny:1b`, that never echoes a prompt. It records every request and counts every
//! connection it accepts: the count is how a test proves a socket was NEVER
//! opened. [`Client`] is the smallest [`HttpTransport`] that speaks to it (one
//! blocking exchange per request), injected the way a host injects `ureq`.
//! Every provider's `base_url` points at the stub, so the fired actions run
//! under root against it.
//!
//! ## Two registries, two walks
//!
//! The registry decides what is cacheable, so the suite walks three of them.
//! The rule is one sentence: a config-derived answer is cacheable exactly when
//! building it asked no server anything (ledger #884).
//!
//! - [`conforms_without_discovery`] walks a **quiet** registry: one provider
//!   naming its model and declaring a vendor that opts into no discovery. It
//!   declares `llm-models`, `llm-select` and `llm-ollama-model` `cacheable`:
//!   each is a function of the registry, held to a cache hit on the second
//!   resolution and to a golden thread besides its own name — `urn:llm:config`,
//!   the registry's thread, which
//!   [`config_derived_results_are_cut_by_the_registry_thread`] cuts by hand.
//!   `llm-config` is cacheable too, but its thread IS its own name, which the
//!   check reads as no thread at all (see the waiver below), so that test holds
//!   it instead.
//! - [`conforms`] walks a **pinned** registry whose provider declares
//!   `vendor: "ollama"`, the opt-in to a live `/api/show` probe. The inventory
//!   and selection ask that server on every resolve, so only `llm-config` and
//!   `llm-ollama-model` are cacheable there (`llm-ollama-model` declared)
//!   ([`answers_that_asked_a_server_are_live`]).
//! - [`conforms_with_a_discovering_provider`] adds a provider that names only
//!   its **server**. Its `:model` probes the backend (so it declares the net
//!   capability and is live), and one discovering provider makes the inventory
//!   and selection live facts too — so nothing is declared cacheable there. The
//!   declaration is true over the REGISTRY walked, not the module in isolation
//!   (conformance PENDING #18/#30/#47).
//!
//! Nothing is `pure`: every cacheable result reads the registry. No opt-outs:
//! every action fires against the stub. BODIES probes deterministic answers;
//! live answers remain explicitly unprobed with the suite's volatility reason. `REQUIRED`
//! checks selection without `needs` and embeddings without each required input.
//! Each ask must accept either prompt or messages alone and refuse both or neither.
//! One per-check waiver, the same in every full walk: `CACHEABLE` for `llm-config`, whose golden thread is the
//! registry thread `urn:llm:config` — its own name. Since conformance 0.5.0 a
//! Source-only endpoint whose only thread is its own name is reported as caching
//! state it never named, and the check cannot tell that from a name something
//! outside cuts (a reload, `urn:kernel:cut`); this one is the latter, and
//! [`config_derived_results_are_cut_by_the_registry_thread`] pins the cut.
//!
//! `SPACE-NAME`: [`ikigai_llm::space`] takes a transport and a registry, and its
//! doors are one set per configured provider, so it is instance-built and
//! declared **host-named** — it claims no name; the host that chose the
//! registry names it (ledger #987). No module namespace: the Turtle face
//! uses `ik:` terms the shared vocabulary defines — every one of them, load
//! shape included ([`a_declared_load_shape_introduces_no_undefined_term`]).
//! NAMES runs: every id is kebab-case.
//!
//! ## What the suite cannot see, pinned by hand
//!
//! - **ENFORCED never reaches a socket**
//!   ([`every_network_action_is_denied_before_any_socket_opens`]): the suite
//!   sees the typed `Denied`; the stub's connection count sees that nothing
//!   connected. Two capability shapes the suite cannot form (PENDING #46): no
//!   grants (the KERNEL's floor refuses on the declared `urn:cap:net:*`) and a
//!   grant on ANOTHER host (the wildcard admits the call and the module's own
//!   per-host rule refuses — typed `Denied` too, for every action, the facade
//!   and a discovering `:model` included). Selection is refused the same two
//!   ways: it answers only with a backend the caller can reach.
//! - **An answer is never cacheable** ([`answers_are_live_by_construction`],
//!   PENDING #22/#64): generation is non-deterministic, so `:ask` is live;
//!   liveness and a discovered identity are live facts. The suite's cache probe
//!   returns early on `Expiry::Always` and cannot tell a decision from an
//!   omission; the stub's hit count can — two resolutions, two requests.
//! - **The registry thread cuts every config-derived result**
//!   ([`config_derived_results_are_cut_by_the_registry_thread`]): CACHEABLE
//!   checks the thread set is non-empty, not that a cut works.
//! - **Declared outputs against what is served** (PENDING #11/#31,
//!   [`declared_outputs_are_the_media_types_served`]): every `as=` face served
//!   is declared, every declared face is served by some call.
//! - **A prompt never appears in the errors this module composes** (PENDING
//!   #67, [`a_prompt_never_appears_in_the_errors_this_module_composes`]): the
//!   denial, a bad `needs=`, a no-match, a discovery failure, and a backend
//!   4xx — where a server that echoes the request beside its `error.message`
//!   still contributes only the message.
//! - **The manifold states the contract**
//!   ([`the_manifold_states_the_contract`]): every input has a class, every
//!   action that reaches the network, and selection, declares exactly
//!   `urn:cap:net:*` and the config reads declare nothing, and only
//!   `needs` / `text` and `model` are required. That a required input is really required is
//!   `REQUIRED`'s since conformance 0.8.0 (PENDING #5/#49); which inputs are
//!   required, and that no other one is, stays pinned here.

use async_trait::async_trait;
use ikigai_conformance::{Check, Checks, Fixture, Report, SpaceNaming, Suite};
use ikigai_core::{
    ArgRef, Capability, EndpointSpace, Error, Expiry, FailureClass, Iri, Kernel, Representation,
    Request, Verb,
};
use ikigai_http::{HttpRequest, HttpResponse, HttpTransport};
use ikigai_llm::{OpenAiConfig, Registry};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use url::Url;

/// The model the stub serves, everywhere it is asked.
const MODEL: &str = "tiny:1b";

/// The scope that admits the stub, and one that admits a host it is not.
const STUB_SCOPE: &str = "urn:cap:net:127.0.0.1";
const OTHER_SCOPE: &str = "urn:cap:net:example.com";

/// The wildcard every network action must declare: "holds some grant under
/// this prefix".
const NET_WILDCARD: &str = "urn:cap:net:*";

/// The registry's golden thread.
const CONFIG_THREAD: &str = "urn:llm:config";

/// The model names the stub answers 429 (with `Retry-After`) and 401 for.
const LIMITED_MODEL: &str = "limited:1b";
const LOCKED_MODEL: &str = "locked:1b";
const RETRY_AFTER_SECS: u64 = 2;

/// The digest the stub's `/api/tags` lists for [`MODEL`].
const DIGEST: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

/// A prompt no stub answer, no description and no error may contain.
const PROMPT: &str = "SECRET-PROMPT-7f3a-never-echoed";

/// One request as the stub received it.
#[derive(Clone, Debug)]
struct Received {
    method: String,
    path: String,
    body: Vec<u8>,
}

/// One HTTP/1.x message off a stream: the start line, the headers, and a body
/// of `Content-Length` bytes (or to EOF).
struct Message {
    start: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

fn read_message(stream: &mut TcpStream) -> Option<Message> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let head_end = loop {
        if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break i + 4;
        }
        let n = stream.read(&mut chunk).ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&chunk[..n]);
    };
    let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
    let mut lines = head.lines();
    let start = lines.next()?.to_string();
    let headers: Vec<(String, String)> = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))
        .collect();
    let len: usize = headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
        .and_then(|(_, v)| v.parse().ok())
        .unwrap_or(0);
    let mut body = buf[head_end..].to_vec();
    while body.len() < len {
        let n = stream.read(&mut chunk).ok()?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&chunk[..n]);
    }
    body.truncate(len);
    Some(Message {
        start,
        headers,
        body,
    })
}

/// A loopback inference server on an ephemeral port speaking Ollama's API
/// shape, recording what it receives and counting what it accepts.
struct Stub {
    addr: SocketAddr,
    connections: Arc<AtomicUsize>,
    received: Arc<Mutex<Vec<Received>>>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Stub {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind a loopback port");
        let addr = listener.local_addr().unwrap();
        let connections = Arc::new(AtomicUsize::new(0));
        let received = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let thread = {
            let (connections, received, stop) =
                (connections.clone(), received.clone(), stop.clone());
            std::thread::spawn(move || {
                for stream in listener.incoming() {
                    let Ok(mut stream) = stream else { continue };
                    if stop.load(Ordering::SeqCst) {
                        break;
                    }
                    connections.fetch_add(1, Ordering::SeqCst);
                    let Some(Message { start, body, .. }) = read_message(&mut stream) else {
                        continue;
                    };
                    let mut parts = start.split_whitespace();
                    let method = parts.next().unwrap_or("").to_string();
                    let path = parts.next().unwrap_or("/").to_string();
                    let (status, reason, body_out) = respond(&method, &path, &body);
                    received
                        .lock()
                        .unwrap()
                        .push(Received { method, path, body });
                    // A rate limit states when to come back.
                    let retry_after = if status == 429 {
                        format!("Retry-After: {RETRY_AFTER_SECS}\r\n")
                    } else {
                        String::new()
                    };
                    let head = format!(
                        "HTTP/1.1 {status} {reason}\r\nConnection: close\r\n{retry_after}\
                         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                        body_out.len()
                    );
                    let _ = stream.write_all(head.as_bytes());
                    let _ = stream.write_all(&body_out);
                    let _ = stream.flush();
                }
            })
        };
        Stub {
            addr,
            connections,
            received,
            stop,
            thread: Some(thread),
        }
    }

    /// A `base_url` on this stub, by the address the capability is granted on.
    fn base(&self, path: &str) -> String {
        format!("http://127.0.0.1:{}{path}", self.addr.port())
    }

    fn connections(&self) -> usize {
        self.connections.load(Ordering::SeqCst)
    }

    fn received(&self) -> Vec<Received> {
        self.received.lock().unwrap().clone()
    }

    /// How many requests reached `path`.
    fn hits(&self, path: &str) -> usize {
        self.received().iter().filter(|r| r.path == path).count()
    }
}

impl Drop for Stub {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        // Unblock the accept loop so the thread sees the flag.
        let _ = TcpStream::connect(self.addr);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// The stub's script: Ollama's routes under `/v1` (the OpenAI-compatible
/// face) and `/api` (the native face: tags, show and embed); under `/echo/v1` a 400 whose body
/// carries the request back beside its `error.message`; anything else a 404.
/// A chat request naming [`LIMITED_MODEL`] is answered 429 with `Retry-After`,
/// and one naming [`LOCKED_MODEL`] 401: the fake origin the `fails_under`
/// probes ask (ledger #1546).
fn respond(method: &str, path: &str, request: &[u8]) -> (u16, &'static str, Vec<u8>) {
    let ok = |body: &str| (200, "OK", body.as_bytes().to_vec());
    let named = serde_json::from_slice::<serde_json::Value>(request)
        .ok()
        .and_then(|v| v["model"].as_str().map(str::to_string));
    match (method, path) {
        ("POST", "/v1/chat/completions") if named.as_deref() == Some(LIMITED_MODEL) => (
            429,
            "Too Many Requests",
            br#"{"error":{"message":"rate limit reached","type":"rate_limit"}}"#.to_vec(),
        ),
        ("POST", "/v1/chat/completions") if named.as_deref() == Some(LOCKED_MODEL) => (
            401,
            "Unauthorized",
            br#"{"error":{"message":"invalid api key","type":"auth"}}"#.to_vec(),
        ),
        ("POST", "/v1/chat/completions") => ok(&format!(
            r#"{{"model":"{MODEL}","choices":[{{"message":{{"role":"assistant","content":"Hello there!"}},"finish_reason":"stop"}}],"usage":{{"total_tokens":7}}}}"#
        )),
        ("GET", "/v1/models") => ok(&format!(r#"{{"object":"list","data":[{{"id":"{MODEL}"}}]}}"#)),
        ("GET", "/api/tags") => ok(&format!(
            r#"{{"models":[{{"name":"{MODEL}","size":1000,"digest":"{DIGEST}"}}]}}"#
        )),
        ("POST", "/api/embed") => ok(&format!(
            r#"{{"model":"{MODEL}","embeddings":[[0.25,-0.5,1.0]]}}"#
        )),
        ("POST", "/api/show") => ok(
            r#"{"details":{"parameter_size":"1B"},"model_info":{"llama.context_length":4096},"capabilities":["completion"]}"#,
        ),
        ("POST", "/echo/v1/chat/completions") => (
            400,
            "Bad Request",
            format!(
                r#"{{"error":{{"message":"bad request","type":"invalid_request_error"}},"echo":{}}}"#,
                serde_json::Value::String(String::from_utf8_lossy(request).into_owned())
            )
            .into_bytes(),
        ),
        _ => (
            404,
            "Not Found",
            br#"{"error":{"message":"no such path","type":"not_found"}}"#.to_vec(),
        ),
    }
}

/// The smallest transport that speaks to the stub: one blocking HTTP/1.1
/// exchange per request.
struct Client;

#[async_trait]
impl HttpTransport for Client {
    async fn send(&self, request: HttpRequest) -> Result<HttpResponse, String> {
        let url = Url::parse(&request.url).map_err(|e| e.to_string())?;
        let host = url.host_str().ok_or("no host")?;
        let port = url.port_or_known_default().ok_or("no port")?;
        let mut target = url.path().to_string();
        if let Some(q) = url.query() {
            target.push('?');
            target.push_str(q);
        }
        let mut stream = TcpStream::connect((host, port)).map_err(|e| e.to_string())?;
        let mut head = format!(
            "{} {target} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\nContent-Length: {}\r\n",
            request.method.as_str(),
            request.body.len()
        );
        for (k, v) in &request.headers {
            head.push_str(&format!("{k}: {v}\r\n"));
        }
        head.push_str("\r\n");
        stream
            .write_all(head.as_bytes())
            .and_then(|()| stream.write_all(&request.body))
            .map_err(|e| e.to_string())?;
        let Message {
            start,
            headers,
            body,
        } = read_message(&mut stream).ok_or("no response")?;
        let status = start
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| format!("bad status line `{start}`"))?;
        Ok(HttpResponse {
            status,
            headers,
            body: body.into(),
        })
    }
}

/// A pinned `ollama` provider on the stub: names its model, declares the
/// traits selection reads (`cost=local` is the fixture's `needs=`), and its
/// `vendor: ollama` opts into native `/api/tags` + `/api/show` discovery.
fn ollama(stub: &Stub, base: &str) -> OpenAiConfig {
    let mut config = OpenAiConfig::ollama(MODEL);
    config.base_url = stub.base(base);
    config.caps.context = Some(4096);
    config.caps.modalities = vec!["text".to_string()];
    config
}

fn pinned(stub: &Stub) -> Registry {
    Registry::single(ollama(stub, "/v1"))
}

/// The pinned registry with a vendor that opts into no discovery: nothing it
/// answers from config asks a server anything.
fn quiet(stub: &Stub) -> Registry {
    let mut registry = pinned(stub);
    registry.providers[0].caps.vendor = Some("mlx".to_string());
    registry
}

/// The pinned registry plus a `server` provider that names only its server:
/// the model is discovered from `GET /v1/models` per resolve.
fn discovering(stub: &Stub) -> Registry {
    let mut registry = pinned(stub);
    let mut server = OpenAiConfig::discovering("server", stub.base("/v1"));
    server.caps.cost = Some("local".to_string());
    server.caps.vendor = Some("mlx".to_string());
    registry.providers.push(server);
    registry
}

/// What the suite's `SPACE-NAME` lines call this module's space: the call that
/// built it.
const SPACE_LABEL: &str = "ikigai_llm::space(transport, registry)";

/// Why `CACHEABLE` is waived for `llm-config`, and only for it.
const CONFIG_THREAD_IS_ITS_OWN_NAME: &str =
    "its golden thread is the registry thread `urn:llm:config`, which is also its own \
     name: every config-derived result hangs on that thread and a reload cuts it, so the \
     name is cut from outside and is not 'no thread' — the check cannot tell the two \
     apart (conformance 0.5.0). Its cache hit, its thread and the cut are pinned by \
     config_derived_results_are_cut_by_the_registry_thread";

/// This module's space over `registry`, built once so that the kernel and the
/// suite's `SPACE-NAME` declaration hold the same instance.
fn space(registry: Registry) -> Arc<EndpointSpace> {
    Arc::new(ikigai_llm::space(Arc::new(Client), registry))
}

fn kernel(registry: Registry) -> Kernel {
    Kernel::new(space(registry))
}

/// The full walk over `registry`, with the two declarations every full walk
/// makes. `space(transport, registry)` is instance-built — its doors are one
/// set per configured provider, and only the host knows which registry it
/// passed in — so it is declared **host-named** and claims no name (ledger
/// #987). `llm-config`'s `CACHEABLE` is waived with [`CONFIG_THREAD_IS_ITS_OWN_NAME`].
fn walk(suite: Suite, registry: Registry) -> Report {
    // RESOLVES exercises messages. REQUIRED supplies a sample prompt alone,
    // then checks that neither input and both inputs are refused.
    const MESSAGES: &str = r#"[{"role":"user","content":"hello"}]"#;
    let mut suite = suite.fixture(Fixture::new("llm-ask", Verb::Source).arg("messages", MESSAGES));
    for provider in &registry.providers {
        suite = suite.fixture(
            Fixture::new(format!("llm-{}-ask", provider.provider), Verb::Source)
                .arg("messages", MESSAGES),
        );
    }
    let space = space(registry);
    let kernel = Kernel::new(space.clone());
    suite
        .opt_out_check(
            "llm-config",
            Check::Cacheable,
            CONFIG_THREAD_IS_ITS_OWN_NAME,
        )
        .body_space(space.clone())
        .host_named_space(SPACE_LABEL, space)
        // FAILURES (conformance 0.10.0, opt-in until 0.11): every action is held to
        // the failure classes it declares (ledger #1546).
        .check_failures()
        .run_blocking(&kernel)
}

/// The suite for this module: `llm-select` needs a `needs=` the grammar
/// admits (the suite's `x` is a grammar error, PENDING #7/#33). The
/// ask fixtures choose messages from the alternatives. Selection also
/// needs the concrete stub host grant: BODIES retains this caller for its bounded
/// collect, whereas a root probe synthesizes only the declared net requirement
/// (`urn:cap:net:*`), which does not grant access to a particular backend host.
fn suite() -> Suite {
    Suite::new().fixture(
        Fixture::new("llm-select", Verb::Source)
            .arg("needs", "cost=local")
            .capability(scoped(&[STUB_SCOPE])),
    )
}

/// [`suite`], plus the model the embedding actions must name: the suite's `x`
/// is not installed on the stub, and a model that is not installed is refused.
/// For a registry with a `vendor: "ollama"` provider, which binds them.
fn embedding_suite() -> Suite {
    ["llm-embed", "llm-ollama-embed"]
        .into_iter()
        .fold(suite(), |suite, id| {
            suite.fixture(
                Fixture::new(id, Verb::Source)
                    .arg("model", MODEL)
                    .arg("text", PROMPT),
            )
        })
}

/// The four endpoints every registry binds, then four per provider, and with
/// `embedders` providers declaring `vendor: "ollama"`, one `:embed` each and the
/// `urn:llm:embed` facade.
fn endpoints(providers: usize, embedders: usize) -> usize {
    4 + 4 * providers + if embedders > 0 { 1 + embedders } else { 0 }
}

/// The walk saw every endpoint, one Source action each, skipped no check, left
/// only the expected live BODIES answers unprobed, and opted nothing out.
/// An endpoint bound without a line here is held to a weaker standard.
fn assert_shape(report: &Report, providers: usize, embedders: usize, live: &[&str]) {
    assert_eq!(
        report.endpoints,
        endpoints(providers, embedders),
        "{report}"
    );
    assert_eq!(
        report.actions,
        endpoints(providers, embedders),
        "one Source action each: {report}"
    );
    assert_eq!(
        report.checks.skipped().count(),
        0,
        "every check runs: {report}"
    );
    // BODIES cannot compare independent calls to live answers. Pin the exact
    // endpoints and reason: deterministic endpoints must be probed, and missing
    // body_space wiring or a different skipped check must still fail this test.
    let mut unprobed = Vec::new();
    for probe in report.unprobed.iter() {
        assert_eq!(probe.check, Check::Bodies, "{report}");
        assert_eq!(probe.verb, Verb::Source, "{report}");
        assert_eq!(
            probe.reason,
            "uncacheable, time-varying, or volatile answer: independent calls cannot establish method agreement (Suite::live, expiry or CACHEABLE's byte comparison)",
            "{report}"
        );
        unprobed.push(probe.endpoint.as_str());
    }
    unprobed.sort_unstable();
    let mut expected = live.to_vec();
    expected.sort_unstable();
    assert_eq!(unprobed, expected, "{report}");
    assert!(report.declared.opted_out.is_empty(), "{report}");
    assert_eq!(
        report
            .declared
            .opted_out_checks
            .iter()
            .map(|o| (o.endpoint.as_str(), o.check))
            .collect::<Vec<_>>(),
        [("llm-config", Check::Cacheable)],
        "the one waiver, and nothing else: {report}"
    );
    assert!(report.declared.pure.is_empty(), "{report}");
    let spaces: Vec<_> = report
        .declared
        .spaces
        .iter()
        .map(|s| (s.label.as_str(), s.naming))
        .collect();
    assert_eq!(spaces, [(SPACE_LABEL, SpaceNaming::HostNamed)], "{report}");
}

/// The stub saw only the routes this module speaks, and each `ask` reached it
/// twice per action (once per valid input) — the facade's and the backend's — because an
/// answer is never served from cache.
fn assert_stub_footprint(stub: &Stub, asks: usize) {
    for r in stub.received() {
        assert!(
            matches!(
                (r.method.as_str(), r.path.as_str()),
                ("POST", "/v1/chat/completions")
                    | ("GET", "/v1/models")
                    | ("GET", "/api/tags")
                    | ("POST", "/api/show")
                    | ("POST", "/api/embed")
            ),
            "an unscripted route was requested: {} {}",
            r.method,
            r.path
        );
    }
    assert_eq!(
        stub.hits("/v1/chat/completions"),
        asks,
        "only valid alternatives and explicit origin probes reach the stub"
    );
}

#[test]
fn conforms_without_discovery() {
    let stub = Stub::start();
    let report = walk(
        suite()
            .cacheable("llm-models")
            .cacheable("llm-select")
            .cacheable("llm-ollama-model"),
        quiet(&stub),
    );
    // Printed even when clean (`--nocapture`): the report is the record.
    eprintln!("{report}");
    assert!(report.is_clean(), "{report}");
    assert_shape(
        &report,
        1,
        0,
        &[
            "llm-ask",
            "llm-ollama-ask",
            "llm-ollama-up",
            "llm-ollama-installed",
        ],
    );
    assert_eq!(
        report.declared.cacheable,
        ["llm-models", "llm-select", "llm-ollama-model"],
        "{report}"
    );
    assert_stub_footprint(&stub, 4);
    assert_eq!(stub.hits("/api/show"), 0, "nothing opted into discovery");
}

#[test]
fn conforms() {
    let stub = Stub::start();
    let report = walk(
        origin_failures(
            embedding_suite()
                .cacheable("llm-ollama-model")
                .cacheable("llm-ollama-embed")
                .cacheable("llm-embed"),
        ),
        pinned(&stub),
    );
    eprintln!("{report}");
    assert!(report.is_clean(), "{report}");
    assert_shape(
        &report,
        1,
        1,
        &[
            "llm-ask",
            "llm-models",
            "llm-select",
            "llm-ollama-ask",
            "llm-ollama-up",
            "llm-ollama-installed",
        ],
    );
    assert_eq!(
        report.declared.cacheable,
        ["llm-ollama-model", "llm-ollama-embed", "llm-embed"],
        "{report}"
    );
    // Two valid asks per action, and one per `fails_under` probe.
    assert_stub_footprint(&stub, 4 + ORIGIN_PROBES);
    assert_origin_failures(&report);
}

/// How many `fails_under` probes [`origin_failures`] adds: two classes, two asks.
const ORIGIN_PROBES: usize = 4;

/// Each ask, the facade's and the backend's, under a fake origin answering 429
/// and one answering 401: it must fail as `retry-after` and `refused`, the classes
/// it declares (ledger #1546). The model name is what the stub keys on.
fn origin_failures(suite: Suite) -> Suite {
    ["llm-ask", "llm-ollama-ask"]
        .into_iter()
        .fold(suite, |suite, id| {
            suite
                .fails_under(
                    Fixture::new(id, Verb::Source).arg("model", LIMITED_MODEL),
                    FailureClass::RetryAfter,
                )
                .fails_under(
                    Fixture::new(id, Verb::Source).arg("model", LOCKED_MODEL),
                    FailureClass::Refused,
                )
        })
}

/// Every probe [`origin_failures`] declared ran, and failed with its class.
fn assert_origin_failures(report: &Report) {
    let probes = &report.declared.evidence.fails_under;
    assert_eq!(probes.len(), ORIGIN_PROBES, "{report}");
    for probe in probes {
        assert_eq!(probe.got, Some(probe.expected), "{report}");
    }
}

#[test]
fn conforms_with_a_discovering_provider() {
    let stub = Stub::start();
    let report = walk(
        embedding_suite()
            .cacheable("llm-ollama-embed")
            .cacheable("llm-embed"),
        discovering(&stub),
    );
    eprintln!("{report}");
    assert!(report.is_clean(), "{report}");
    assert_shape(
        &report,
        2,
        1,
        &[
            "llm-ask",
            "llm-models",
            "llm-select",
            "llm-ollama-ask",
            "llm-ollama-up",
            "llm-ollama-installed",
            "llm-server-ask",
            "llm-server-up",
            "llm-server-installed",
            "llm-server-model",
        ],
    );
    assert_eq!(
        report.declared.cacheable,
        ["llm-ollama-embed", "llm-embed"],
        "{report}"
    );
    assert_stub_footprint(&stub, 6);
}

/// `ik:batchAt` is emitted only when a provider declares a load shape, so
/// neither [`conforms`] nor [`conforms_with_a_discovering_provider`] walks a
/// graph that carries it — the term would be covered by nothing. This walks
/// one that does. It is the inverse of the pin it replaces: the vocabulary
/// lacked `ik:batchAt` until 0.1.69, this asserted the finding, and defining
/// the term flipped it (core #107, vocab 0.1.69).
///
/// It is not a string check: the check PARSES the face (oxrdfio) before reading
/// its terms, so an unparseable graph is a finding too — which is what covers
/// the `@prefix xsd:` line the tagged `ik:batchAt` literal now needs.
///
/// `DATATYPES` (on by default since conformance 0.11.0) runs here too, because
/// this is the one graph that carries `ik:batchAt`: its `rdfs:range` is
/// `xsd:positiveInteger`, which a bare Turtle `2` (an `xsd:integer`) does not
/// state, so the literal must stay tagged.
#[test]
fn a_declared_load_shape_introduces_no_undefined_term() {
    let stub = Stub::start();
    let mut registry = pinned(&stub);
    registry.providers[0].caps.batch_at = Some(2);
    let report = suite()
        .checks(Checks::VOCABULARY | Checks::DATATYPES)
        .run_blocking(&kernel(registry));
    eprintln!("{report}");
    assert!(report.checks.contains(Check::Datatypes), "{report}");
    assert!(report.is_clean(), "{report}");
}

fn request(verb: Verb, iri: &str, args: &[(&str, &str)]) -> Request {
    let mut request = Request::new(verb, Iri::parse(iri).unwrap());
    for (name, value) in args {
        request = request.with_arg(*name, ArgRef::Inline(value.as_bytes().to_vec()));
    }
    request
}

fn issue(
    kernel: &Kernel,
    iri: &str,
    args: &[(&str, &str)],
    capability: &Capability,
) -> Result<Representation, Error> {
    futures::executor::block_on(kernel.issue(request(Verb::Source, iri, args), capability))
}

fn scoped(scopes: &[&str]) -> Capability {
    Capability::scoped(scopes.iter().map(|s| s.to_string()))
}

/// Every action that reaches the network, over the discovering registry: the
/// facades, and per provider `:ask` / `:up` / `:installed`, plus the
/// discovering provider's `:model` and the `vendor: "ollama"` provider's `:embed`.
const NETWORK_ACTIONS: [&str; 10] = [
    "urn:llm:ask",
    "urn:llm:embed",
    "urn:llm:ollama:embed",
    "urn:llm:ollama:ask",
    "urn:llm:ollama:up",
    "urn:llm:ollama:installed",
    "urn:llm:server:ask",
    "urn:llm:server:up",
    "urn:llm:server:installed",
    "urn:llm:server:model",
];

/// The config reads: no capability. (`urn:llm:models` fills gaps from a
/// backend's discovery where the caller's grant reaches it, and otherwise
/// answers from the declared profile without opening a socket.)
const CONFIG_READS: [&str; 3] = ["urn:llm:config", "urn:llm:models", "urn:llm:ollama:model"];

/// Selection: config-derived, but its answer is a backend the caller can
/// REACH, so it declares the net wildcard and is refused without a grant.
const SELECT: &str = "urn:llm:select";

/// Under no grants — and under a grant on another host — every network action
/// refuses with a typed, permanent `Denied`, and the stub accepts no
/// connection. Two gates are in play: with no net grant at all the KERNEL
/// refuses on the declared `urn:cap:net:*` before the endpoint runs; with a
/// grant on another host the wildcard admits the call and the module's
/// per-host rule refuses it, naming the host. Under a grant on the stub's host
/// the call connects.
#[test]
fn every_network_action_is_denied_before_any_socket_opens() {
    let stub = Stub::start();
    let kernel = kernel(discovering(&stub));
    for (capability, gate) in [
        (scoped(&[]), NET_WILDCARD),
        (scoped(&[OTHER_SCOPE]), "127.0.0.1"),
    ] {
        for iri in NETWORK_ACTIONS {
            let err = issue(&kernel, iri, &[("prompt", PROMPT)], &capability)
                .err()
                .unwrap_or_else(|| panic!("{iri} resolved under {capability:?}"));
            assert!(matches!(err, Error::Denied(_)), "{iri}: {err:?}");
            assert!(!err.is_transient(), "{iri}: {err:?}");
            assert!(
                err.to_string().contains(gate),
                "{iri}: the denial names what refused it: {err}"
            );
        }
        // Selection is refused too, and names no backend: under no grants by
        // the kernel's floor, under a grant on another host because no backend
        // the capability can reach satisfies the requirement.
        let err = issue(&kernel, SELECT, &[("needs", "cost=local")], &capability)
            .err()
            .unwrap_or_else(|| panic!("{SELECT} resolved under {capability:?}"));
        assert!(matches!(err, Error::Denied(_)), "{SELECT}: {err:?}");
        assert!(!err.is_transient(), "{SELECT}: {err:?}");
        // The config reads are not gated: they answer under no grants at all.
        for iri in CONFIG_READS {
            issue(&kernel, iri, &[], &capability).unwrap_or_else(|e| panic!("{iri}: {e}"));
        }
    }
    assert_eq!(
        stub.connections(),
        0,
        "the gate precedes the socket: nothing connected"
    );
    let up = issue(&kernel, "urn:llm:ollama:up", &[], &scoped(&[STUB_SCOPE])).unwrap();
    assert_eq!(up.bytes, b"true");
    assert_eq!(stub.connections(), 1, "a granted host connects");
}

/// An answer is never cacheable: generation is non-deterministic, so two
/// identical asks are two requests. Liveness and a discovered identity are
/// live facts. The suite cannot see this (its cache probe returns early on
/// `Expiry::Always`); the stub's hit count can.
#[test]
fn answers_are_live_by_construction() {
    let stub = Stub::start();
    let kernel = kernel(discovering(&stub));
    let root = Capability::root();
    for (iri, path, args) in [
        (
            "urn:llm:ollama:ask",
            "/v1/chat/completions",
            vec![("prompt", PROMPT), ("temperature", "0")],
        ),
        ("urn:llm:ollama:up", "/v1/models", vec![]),
        ("urn:llm:server:model", "/v1/models", vec![]),
    ] {
        let before = stub.hits(path);
        for _ in 0..2 {
            let repr = issue(&kernel, iri, &args, &root).unwrap_or_else(|e| panic!("{iri}: {e}"));
            assert_eq!(repr.expiry, Expiry::Always, "{iri} is live");
            assert!(
                repr.threads().is_empty(),
                "{iri}: a live fact names no thread"
            );
        }
        assert_eq!(
            stub.hits(path),
            before + 2,
            "{iri}: two resolutions, two requests — even at temperature 0"
        );
        assert!(!kernel.is_cached(&request(Verb::Source, iri, &args), &root));
    }
}

/// Every config-derived result is cacheable under the registry's one thread,
/// `urn:llm:config`, and cutting it evicts all of them — the hook a live
/// reload will use, and the thread a copy cached across a mount can be cut by.
/// Walked over the quiet registry: until ledger #884 this ran over the pinned
/// one and asserted that an inventory and a selection built from a live
/// `/api/show` probe were cached for ever, which is the defect
/// [`answers_that_asked_a_server_are_live`] now pins the other way.
#[test]
fn config_derived_results_are_cut_by_the_registry_thread() {
    let stub = Stub::start();
    let kernel = kernel(quiet(&stub));
    let root = Capability::root();
    let requests: Vec<Request> = CONFIG_READS
        .iter()
        .chain([SELECT].iter())
        .map(|iri| request(Verb::Source, iri, &[("needs", "cost=local")]))
        .collect();
    for req in &requests {
        let repr = futures::executor::block_on(kernel.issue(req.clone(), &root))
            .unwrap_or_else(|e| panic!("{}: {e}", req.target));
        assert_eq!(repr.expiry, Expiry::Never, "{}", req.target);
        // Since core 0.1.73 the kernel also hangs every cacheable answer from its
        // own canonical target's thread (ledger #512 hole A), so the set is the
        // registry thread plus, at most, the request's own name: never a foreign
        // thread. Spelled to hold on either side of 0.1.73.
        let threads: Vec<String> = repr.threads().iter().map(|t| t.to_string()).collect();
        let own = req.target.as_str();
        assert!(
            threads.iter().any(|t| t == CONFIG_THREAD),
            "{own}: hangs from the registry thread, got {threads:?}"
        );
        assert!(
            threads.iter().all(|t| t == CONFIG_THREAD || t == own),
            "{own}: carries only the registry thread and its own name, got {threads:?}"
        );
        assert!(kernel.is_cached(req, &root), "{}", req.target);
    }
    kernel.cut(CONFIG_THREAD);
    for req in &requests {
        assert!(
            !kernel.is_cached(req, &root),
            "{}: one cut evicts every config-derived result",
            req.target
        );
    }
}

/// An inventory or a selection whose building asked a server — here Ollama's
/// `/api/show`, which a declared `vendor: "ollama"` opts into — is a live fact:
/// two resolutions, two probes, no thread, nothing cached. Before ledger #884 it
/// was marked permanent under the registry thread, so a selection taken while
/// Ollama was down was served until restart.
#[test]
fn answers_that_asked_a_server_are_live() {
    let stub = Stub::start();
    let kernel = kernel(pinned(&stub));
    let root = Capability::root();
    for (iri, args) in [
        ("urn:llm:models", vec![]),
        ("urn:llm:models", vec![("as", "text/turtle")]),
        (SELECT, vec![("needs", "cost=local")]),
    ] {
        let before = stub.hits("/api/show");
        for _ in 0..2 {
            let repr = issue(&kernel, iri, &args, &root).unwrap_or_else(|e| panic!("{iri}: {e}"));
            assert_eq!(repr.expiry, Expiry::Always, "{iri} {args:?} is live");
            assert!(
                repr.threads().is_empty(),
                "{iri}: a live fact names no thread"
            );
        }
        assert_eq!(
            stub.hits("/api/show"),
            before + 2,
            "{iri} {args:?}: two resolutions, two probes"
        );
        assert!(!kernel.is_cached(&request(Verb::Source, iri, &args), &root));
    }
}

fn declared_outputs(kernel: &Kernel, iri: &str) -> Vec<String> {
    kernel
        .describe_pattern(iri)
        .unwrap_or_else(|| panic!("{iri} describes itself"))
        .outputs
        .iter()
        .map(|o| ikigai_conformance::rdf::bare_media_type(o))
        .collect()
}

/// What `ikigai-conformance` 0.1.0 does not check (its PENDING #11): a
/// declared output that is not an RDF face is never compared with what the
/// action serves. Every action, under each `as=` it takes: the media type
/// served is one the description declares, and every declared output is
/// served by some call.
#[test]
fn declared_outputs_are_the_media_types_served() {
    let stub = Stub::start();
    let kernel = kernel(discovering(&stub));
    let root = Capability::root();
    let json = ("as", "application/json");
    let calls: Vec<(&str, Vec<(&str, &str)>)> = vec![
        ("urn:llm:ask", vec![("prompt", PROMPT)]),
        ("urn:llm:ask", vec![("prompt", PROMPT), json]),
        ("urn:llm:ollama:ask", vec![("prompt", PROMPT)]),
        ("urn:llm:ollama:ask", vec![("prompt", PROMPT), json]),
        ("urn:llm:config", vec![]),
        ("urn:llm:models", vec![]),
        ("urn:llm:models", vec![("as", "text/turtle")]),
        ("urn:llm:select", vec![("needs", "cost=local")]),
        ("urn:llm:select", vec![("needs", "cost=local"), json]),
        ("urn:llm:ollama:up", vec![]),
        ("urn:llm:ollama:installed", vec![]),
        ("urn:llm:ollama:installed", vec![json]),
        ("urn:llm:ollama:model", vec![]),
        ("urn:llm:server:model", vec![]),
        ("urn:llm:embed", vec![("text", PROMPT), ("model", MODEL)]),
        (
            "urn:llm:ollama:embed",
            vec![("text", PROMPT), ("model", MODEL), json],
        ),
    ];
    let mut served_by_iri: std::collections::BTreeMap<&str, Vec<String>> = Default::default();
    for (iri, args) in &calls {
        let repr =
            issue(&kernel, iri, args, &root).unwrap_or_else(|e| panic!("{iri} {args:?}: {e}"));
        let got = ikigai_conformance::rdf::bare_media_type(&repr.repr_type.media_type);
        let declared = declared_outputs(&kernel, iri);
        assert!(
            declared.contains(&got),
            "{iri} {args:?} served `{got}`, declared only {declared:?}"
        );
        served_by_iri.entry(iri).or_default().push(got);
    }
    for (iri, served) in served_by_iri {
        for face in declared_outputs(&kernel, iri) {
            assert!(
                served.contains(&face),
                "{iri} declares `{face}` but no call above served it"
            );
        }
    }
}

/// A prompt travels to the backend and nowhere else. The errors this module
/// composes — a capability denial, a bad `needs=`, a no-match, a discovery
/// failure, a backend 4xx — never carry it, and a server that echoes the
/// request beside its `error.message` (the `/echo` route) contributes only
/// the message. An error travels through traces, logs and MCP replies.
#[test]
fn a_prompt_never_appears_in_the_errors_this_module_composes() {
    let stub = Stub::start();
    let root = Capability::root();
    let mut registry = discovering(&stub);
    registry.providers.push(ollama(&stub, "/echo/v1"));
    registry.providers[2].provider = "echo".to_string();
    let mut absent = OpenAiConfig::discovering("absent", stub.base("/missing/v1"));
    absent.caps.vendor = Some("mlx".to_string());
    registry.providers.push(absent);
    let kernel = kernel(registry);
    let errors: Vec<(&str, Error)> = vec![
        (
            "denied",
            issue(
                &kernel,
                "urn:llm:ollama:ask",
                &[("prompt", PROMPT)],
                &scoped(&[OTHER_SCOPE]),
            )
            .unwrap_err(),
        ),
        (
            "bad needs",
            issue(
                &kernel,
                "urn:llm:ask",
                &[("prompt", PROMPT), ("needs", "speed>=9")],
                &root,
            )
            .unwrap_err(),
        ),
        (
            "no match",
            issue(
                &kernel,
                "urn:llm:ask",
                &[("prompt", PROMPT), ("needs", "audio")],
                &root,
            )
            .unwrap_err(),
        ),
        (
            "discovery failed",
            issue(&kernel, "urn:llm:absent:ask", &[("prompt", PROMPT)], &root).unwrap_err(),
        ),
        (
            "backend 4xx",
            issue(&kernel, "urn:llm:echo:ask", &[("prompt", PROMPT)], &root).unwrap_err(),
        ),
    ];
    for (case, err) in &errors {
        let text = format!("{err} / {err:?}");
        assert!(
            !text.contains(PROMPT),
            "{case}: the error carries the prompt: {text}"
        );
    }
    // The 4xx case is the one where a SERVER put the prompt in its body.
    let echoed = stub
        .received()
        .into_iter()
        .find(|r| r.path == "/echo/v1/chat/completions")
        .expect("the echo route was asked");
    assert!(String::from_utf8_lossy(&echoed.body).contains(PROMPT));
    let (_, backend_error) = &errors[4];
    assert!(
        backend_error.to_string().contains("400: bad request"),
        "only the server's error.message is kept: {backend_error}"
    );
    assert!(
        !backend_error.to_string().contains("echo"),
        "the fields beside error.message are dropped: {backend_error}"
    );
}

/// The contract as the manifold states it: one Source action per endpoint,
/// every input has a class, every network action and selection declare
/// exactly the net wildcard and every config read declares nothing, and only
/// `needs` (selection), and `text` and `model` (the
/// embeddings: a model is always named) are required.
#[test]
fn the_manifold_states_the_contract() {
    let stub = Stub::start();
    let kernel = kernel(discovering(&stub));
    for iri in NETWORK_ACTIONS
        .iter()
        .chain(CONFIG_READS.iter())
        .chain([SELECT].iter())
    {
        let description = kernel.describe_pattern(iri).unwrap();
        let specs = description.action_specs();
        assert_eq!(specs.len(), 1, "{iri}: one action");
        let spec = &specs[0];
        assert_eq!(spec.verb, Verb::Source, "{iri}");
        let expected: &[&str] = if NETWORK_ACTIONS.contains(iri) || *iri == SELECT {
            &[NET_WILDCARD]
        } else {
            &[]
        };
        assert_eq!(spec.requires, expected, "{iri}: declared = enforced");
        for input in &spec.inputs {
            assert!(
                input.class.as_deref().is_some_and(|c| c.contains(':')),
                "{iri}: input `{}` has a class",
                input.name
            );
        }
        if iri.ends_with(":ask") {
            assert_eq!(
                spec.groups,
                [ikigai_core::InputGroup::exactly_one(["prompt", "messages"]).pipe("prompt")],
                "{iri}"
            );
        }
        let required: Vec<&str> = spec
            .inputs
            .iter()
            .filter(|i| i.required)
            .map(|i| i.name.as_str())
            .collect();
        let expected: &[&str] = if iri.ends_with(":embed") {
            &["text", "model"]
        } else if *iri == "urn:llm:select" {
            &["needs"]
        } else {
            &[]
        };
        assert_eq!(required, expected, "{iri}: the required inputs");
    }
}
