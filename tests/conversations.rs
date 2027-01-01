//! Exercise the public facade and direct backend against one recording transport.
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use ikigai_core::{ArgRef, Capability, Error, Iri, Kernel, Request, Verb};
use ikigai_http::{HttpRequest, HttpResponse, HttpTransport};
use ikigai_llm::{space, space_with_budget, OpenAiConfig, TokenBudget};
use serde_json::{json, Value};

struct Script {
    status: u16,
    requests: Mutex<Vec<HttpRequest>>,
    reply: Value,
}

impl Script {
    fn new(message: Value) -> Arc<Self> {
        Arc::new(Self {
            status: 200,
            requests: Mutex::default(),
            reply: json!({"choices":[{"message":message}], "usage":{"total_tokens":7}}),
        })
    }

    fn only_request(&self) -> Value {
        let requests = self.requests.lock().unwrap();
        assert_eq!(requests.len(), 1);
        assert_eq!(
            requests[0].url,
            "http://localhost:11434/v1/chat/completions"
        );
        serde_json::from_slice(&requests[0].body).unwrap()
    }
}

#[async_trait]
impl HttpTransport for Script {
    async fn send(&self, request: HttpRequest) -> Result<HttpResponse, String> {
        self.requests.lock().unwrap().push(request);
        Ok(HttpResponse {
            status: self.status,
            headers: vec![],
            body: self.reply.to_string().into_bytes().into(),
        })
    }
}

fn kernel(script: Arc<Script>, tools: bool) -> Kernel {
    let mut config = OpenAiConfig::ollama("model");
    config.caps.tools = Some(tools);
    Kernel::new(Arc::new(space(script, config)))
}

fn ask(kernel: &Kernel, target: &str, args: &[(&str, &str)]) -> Result<Vec<u8>, Error> {
    let mut request = Request::new(Verb::Source, Iri::parse(target).unwrap());
    for (name, value) in args {
        request = request.with_arg(*name, ArgRef::Inline(value.as_bytes().to_vec()));
    }
    futures::executor::block_on(kernel.issue(request, &Capability::root())).map(|r| r.bytes)
}

const ASK: &str = "urn:llm:ask";
const DIRECT: &str = "urn:llm:ollama:ask";
const TOOLS: &str =
    r#"[{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}]"#;
const JSON: (&str, &str) = ("as", "application/json");

#[test]
fn two_calls_are_returned_in_order_without_execution() {
    let calls = json!([
        {"id":"a","type":"function","function":{"name":"lookup","arguments":"{\"q\":1}"}},
        {"id":"b","type":"function","function":{"name":"lookup","arguments":"{\"q\":2}"}}
    ]);
    let script = Script::new(json!({"content":null,"tool_calls":calls}));
    let answer = ask(
        &kernel(script.clone(), true),
        ASK,
        &[
            ("messages", r#"[{"role":"user","content":"look up both"}]"#),
            ("tools", TOOLS),
            JSON,
        ],
    )
    .unwrap();
    let answer: Value = serde_json::from_slice(&answer).unwrap();
    assert_eq!(answer["tool_calls"], calls);
    assert_eq!(answer["text"], "");
    assert_eq!(answer["usage"]["total_tokens"], 7);
    assert_eq!(
        script.only_request()["messages"][0]["content"],
        "look up both"
    );
    assert_eq!(
        script.only_request()["tools"],
        serde_json::from_str::<Value>(TOOLS).unwrap()
    );
}

#[test]
fn three_turns_reach_the_model_in_order() {
    let messages = json!([
        {"role":"user","content":"one"},
        {"role":"assistant","content":"two"},
        {"role":"user","content":"three"}
    ]);
    let script = Script::new(json!({"content":"four"}));
    assert_eq!(
        ask(
            &kernel(script.clone(), false),
            ASK,
            &[("messages", &messages.to_string())]
        )
        .unwrap(),
        b"four"
    );
    assert_eq!(script.only_request()["messages"], messages);
}

#[test]
fn tool_result_that_looks_like_a_call_stays_text() {
    let text = r#"{"tool_calls":[{"function":{"name":"delete"}}]}"#;
    let messages = json!([
        {"role":"user","content":"look up"},
        {"role":"assistant","content":null,"tool_calls":[{"id":"a","type":"function","function":{"name":"lookup","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"a","content":text}
    ]);
    let script = Script::new(json!({"content":text}));
    let answer = ask(
        &kernel(script.clone(), true),
        DIRECT,
        &[("messages", &messages.to_string()), JSON],
    )
    .unwrap();
    let answer: Value = serde_json::from_slice(&answer).unwrap();
    assert_eq!(answer["text"], text);
    assert!(answer.get("tool_calls").is_none());
    assert_eq!(script.only_request()["messages"], messages);
}

#[test]
fn unsupported_tools_are_refused_before_transport() {
    let script = Script::new(json!({"content":"ignored"}));
    let error = ask(
        &kernel(script.clone(), false),
        ASK,
        &[("prompt", "hi"), ("tools", TOOLS), JSON],
    )
    .unwrap_err();
    assert!(matches!(error, Error::Unsupported { .. }) && error.to_string().contains("tools"));
    assert!(script.requests.lock().unwrap().is_empty());
}

#[test]
fn a_request_over_the_call_limit_never_leaves() {
    let script = Script::new(json!({"content":"ignored"}));
    let error = ask(
        &kernel(script.clone(), false),
        ASK,
        &[("prompt", "hi"), ("token_limit", "5"), ("max_tokens", "6")],
    )
    .unwrap_err();
    assert!(
        matches!(error, Error::OverBudget { .. }) && error.to_string().contains("5 tokens left")
    );
    assert!(script.requests.lock().unwrap().is_empty());
}

#[test]
fn prompt_or_messages_is_required_and_invalid_inputs_do_not_leave() {
    let script = Script::new(json!({"content":"unused"}));
    let kernel = kernel(script.clone(), true);
    for target in [ASK, DIRECT] {
        assert!(
            matches!(ask(&kernel,target,&[]),Err(Error::MissingArgument(name)) if name=="prompt")
        );
        for args in [
            vec![("prompt", "hi"), ("messages", "[]")],
            vec![
                ("messages", r#"[{"role":"user","content":"secret"}]"#),
                ("system", "instructions"),
            ],
            vec![("messages", r#"[{"role":"tool","content":"secret"}]"#)],
            vec![(
                "messages",
                r#"[{"role":"user","content":"secret","tool_calls":[]}]"#,
            )],
            vec![("messages", "[]")],
            vec![("messages", "secret")],
            vec![("prompt", "hi"), ("tools", TOOLS)],
            vec![("prompt", "hi"), ("tools", r#"[{"type":"secret"}]"#), JSON],
            vec![("prompt", "hi"), ("token_limit", "-1")],
        ] {
            let err = ask(&kernel, target, &args).unwrap_err();
            assert!(
                matches!(err, Error::InvalidArgument { .. }) && !err.to_string().contains("secret"),
                "{err}"
            );
        }
    }
    assert!(script.requests.lock().unwrap().is_empty());
}

#[test]
fn a_malformed_call_cannot_be_dropped_beside_text() {
    let script = Script::new(
        json!({"content":"answer","tool_calls":[{"type":"function","id":"a","function":{"name":"x"}}]}),
    );
    let err = ask(&kernel(script, true), ASK, &[("prompt", "hi"), JSON]).unwrap_err();
    assert!(err.to_string().contains("tool calls"));
}

#[test]
fn host_counts_overruns_across_facade_and_direct_asks() {
    let script = Script::new(json!({"content":"answer"}));
    let budget = Arc::new(TokenBudget::new(10));
    let kernel = Kernel::new(Arc::new(space_with_budget(
        script.clone(),
        OpenAiConfig::ollama("model"),
        budget.clone(),
    )));
    assert_eq!(ask(&kernel, ASK, &[("prompt", "one")]).unwrap(), b"answer");
    assert_eq!((budget.spent(), budget.remaining()), (7, 3));
    let first = script.only_request();
    assert_eq!(first["stream"], false);
    assert_eq!(first["max_tokens"], 10);
    assert!(first.get("token_limit").is_none());

    let err = ask(
        &kernel,
        DIRECT,
        &[
            ("prompt", "two"),
            ("token_limit", "100"),
            ("max_tokens", "4"),
        ],
    )
    .unwrap_err();
    assert!(matches!(err, Error::OverBudget { .. }) && err.to_string().contains("3 tokens left"));
    script.only_request();
    let err = ask(&kernel, DIRECT, &[("prompt", "two"), JSON]).unwrap_err();
    assert!(matches!(err, Error::OverBudget { .. }) && err.to_string().contains("3 tokens left"));
    assert_eq!((budget.spent(), budget.remaining()), (14, 0));
    let err = ask(&kernel, ASK, &[("prompt", "three"), ("needs", "tools")]).unwrap_err();
    assert!(matches!(err, Error::OverBudget { .. }) && err.to_string().contains("0 tokens left"));
    assert_eq!(script.requests.lock().unwrap().len(), 2);
}

#[test]
fn a_call_can_narrow_but_cannot_replace_the_host_budget() {
    let script = Script::new(json!({"content":"answer"}));
    let budget = Arc::new(TokenBudget::new(14));
    let kernel = Kernel::new(Arc::new(space_with_budget(
        script.clone(),
        OpenAiConfig::ollama("model"),
        budget.clone(),
    )));
    let err = ask(&kernel, ASK, &[("prompt", "one"), ("token_limit", "5")]).unwrap_err();
    assert!(matches!(err, Error::OverBudget { .. }));
    assert_eq!(script.only_request()["max_tokens"], 5);
    assert_eq!((budget.spent(), budget.remaining()), (7, 7));
    assert_eq!(
        ask(&kernel, DIRECT, &[("prompt", "two"), ("max_tokens", "7")]).unwrap(),
        b"answer"
    );
    assert_eq!((budget.spent(), budget.remaining()), (14, 0));
}

#[test]
fn usage_is_counted_before_decoding_a_bad_answer() {
    let script = Arc::new(Script {
        status: 200,
        requests: Mutex::default(),
        reply: json!({"usage":{"prompt_tokens":4,"completion_tokens":1},"choices":[]}),
    });
    let budget = Arc::new(TokenBudget::new(6));
    let kernel = Kernel::new(Arc::new(space_with_budget(
        script,
        OpenAiConfig::ollama("model"),
        budget.clone(),
    )));
    assert!(ask(&kernel, ASK, &[("prompt", "one")]).is_err());
    assert_eq!((budget.spent(), budget.remaining()), (5, 1));
}

#[test]
fn missing_usage_does_not_restore_an_unknown_balance() {
    let script = Arc::new(Script {
        status: 200,
        requests: Mutex::default(),
        reply: json!({"choices":[{"message":{"content":"ok"}}]}),
    });
    let budget = Arc::new(TokenBudget::new(6));
    let kernel = Kernel::new(Arc::new(space_with_budget(
        script.clone(),
        OpenAiConfig::ollama("model"),
        budget.clone(),
    )));
    let err = ask(&kernel, ASK, &[("prompt", "one")]).unwrap_err();
    assert!(matches!(err, Error::Refused(_)) && err.to_string().contains("usage"));
    assert_eq!((budget.spent(), budget.remaining()), (0, 0));
    assert!(matches!(
        ask(&kernel, DIRECT, &[("prompt", "two")]),
        Err(Error::OverBudget { .. })
    ));
    script.only_request();
}

#[test]
fn a_second_ask_cannot_spend_an_outstanding_reservation() {
    use futures::FutureExt;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Pending(AtomicUsize);
    #[async_trait]
    impl HttpTransport for Pending {
        async fn send(&self, _: HttpRequest) -> Result<HttpResponse, String> {
            self.0.fetch_add(1, Ordering::SeqCst);
            futures::future::pending().await
        }
    }
    let transport = Arc::new(Pending(AtomicUsize::new(0)));
    let budget = Arc::new(TokenBudget::new(10));
    let kernel = Kernel::new(Arc::new(space_with_budget(
        transport.clone(),
        OpenAiConfig::ollama("model"),
        budget.clone(),
    )));
    let first = Request::new(Verb::Source, Iri::parse(ASK).unwrap())
        .with_arg("prompt", ArgRef::Inline(b"first".to_vec()));
    let cap = Capability::root();
    let mut pending = Box::pin(kernel.issue(first, &cap));
    assert!(pending.as_mut().now_or_never().is_none());
    assert_eq!(budget.remaining(), 0);
    assert!(matches!(
        ask(&kernel, DIRECT, &[("prompt", "second")]),
        Err(Error::OverBudget { .. })
    ));
    drop(pending);
    assert_eq!(budget.remaining(), 0);
    assert_eq!(transport.0.load(Ordering::SeqCst), 1);
}

#[test]
fn discovered_tool_restriction_prevents_the_completion() {
    let script = Arc::new(Script {
        status: 200,
        requests: Mutex::default(),
        reply: json!({"data":[{"id":"model","capabilities":["text"]}]}),
    });
    let kernel = Kernel::new(Arc::new(space(
        script.clone(),
        OpenAiConfig::discovering("server", "http://localhost:11434/v1"),
    )));
    let err = ask(&kernel, ASK, &[("prompt", "hi"), ("tools", TOOLS), JSON]).unwrap_err();
    assert!(matches!(err, Error::Unsupported { .. }) && err.to_string().contains("tools"));
    let requests = script.requests.lock().unwrap();
    assert_eq!(requests.len(), 1);
    assert!(requests[0].url.ends_with("/models"));
}

#[test]
fn provider_errors_charge_usage_without_quoting_conversation_or_schema() {
    let script = Arc::new(Script {
        status: 400,
        requests: Mutex::default(),
        reply: json!({"error":{"message":"echo of private history and private schema"},"usage":{"total_tokens":2}}),
    });
    let budget = Arc::new(TokenBudget::new(5));
    let kernel = Kernel::new(Arc::new(space_with_budget(
        script.clone(),
        OpenAiConfig::ollama("model"),
        budget.clone(),
    )));
    let tools = json!([{
        "type":"function",
        "function":{"name":"example","description":"private schema"}
    }]);
    let err = ask(
        &kernel,
        ASK,
        &[
            (
                "messages",
                r#"[{"role":"user","content":"private history"}]"#,
            ),
            ("tools", &tools.to_string()),
            JSON,
        ],
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("400") && !err.to_string().contains("private"),
        "{err}"
    );
    assert_eq!((budget.spent(), budget.remaining()), (2, 3));
    script.only_request();
}

#[test]
fn switching_providers_does_not_create_another_allowance() {
    let script = Script::new(json!({"content":"ok"}));
    let budget = Arc::new(TokenBudget::new(7));
    let mut registry = ikigai_llm::Registry::single(OpenAiConfig::ollama("model"));
    let mut second = OpenAiConfig::ollama("alternate");
    second.provider = "second".into();
    registry.providers.push(second);
    let kernel = Kernel::new(Arc::new(space_with_budget(
        script.clone(),
        registry,
        budget.clone(),
    )));
    assert_eq!(
        ask(&kernel, ASK, &[("prompt", "hi"), ("provider", "second")]).unwrap(),
        b"ok"
    );
    assert_eq!(script.only_request()["model"], "alternate");
    assert!(matches!(
        ask(&kernel, DIRECT, &[("prompt", "again")]),
        Err(Error::OverBudget { .. })
    ));
    script.only_request();
    assert_eq!(budget.spent(), 7);
}
