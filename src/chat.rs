//! OpenAI-compatible chat data. Only structured fields carry calls.
//! Content and function arguments are opaque text, never instructions to this crate.
use ikigai_core::{Error, Invocation, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::optional_str;

/// A proposed call in the JSON answer or an assistant history entry.
/// The caller decides whether it may execute it under its own grant.
#[derive(Debug, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum ToolCall {
    /// A function call and the ID to use in the corresponding tool message.
    Function {
        /// Provider's correlation ID.
        id: String,
        /// Function name and untrusted arguments.
        function: FunctionCall,
        /// Uninterpreted call fields to restore on the next turn.
        #[serde(default, skip_serializing_if = "Map::is_empty")]
        provider_fields: Map<String, Value>,
    },
}

/// The model's proposed arguments remain a string even when they resemble JSON.
#[derive(Debug, Deserialize, Serialize)]
pub struct FunctionCall {
    /// Name proposed by the model.
    pub name: String,
    /// Unvalidated argument text supplied by the model.
    pub arguments: String,
    /// Uninterpreted function fields to restore on the next turn.
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub provider_fields: Map<String, Value>,
}

fn extras(value: &Value, known: &[&str]) -> Map<String, Value> {
    value
        .as_object()
        .into_iter()
        .flatten()
        .filter(|(name, _)| !known.contains(&name.as_str()))
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect()
}

const CALL: &[&str] = &["id", "type", "function"];
const FUNCTION: &[&str] = &["name", "arguments"];
const MESSAGE: &[&str] = &["role", "content", "tool_calls", "refusal"];

fn calls(value: &Value) -> Option<Vec<ToolCall>> {
    value
        .as_array()?
        .iter()
        .map(|call| {
            let f = &call["function"];
            let name = f["name"].as_str()?;
            let id = call["id"].as_str()?;
            if call["type"] != "function" || id.trim().is_empty() || name.trim().is_empty() {
                return None;
            }
            Some(ToolCall::Function {
                id: id.into(),
                function: FunctionCall {
                    name: name.into(),
                    arguments: f["arguments"].as_str()?.into(),
                    provider_fields: extras(f, FUNCTION),
                },
                provider_fields: extras(call, CALL),
            })
        })
        .collect()
}

/// Response and choice metadata belong to the answer only. The assistant
/// message and each proposed call carry their own wire extensions.
pub(super) fn add_fields(envelope: &mut Value, response: &Value) {
    let choice = &response["choices"][0];
    let mut fields = Map::new();
    for (key, source, known) in [
        ("response", response, &["model", "usage", "choices"][..]),
        ("choice", choice, &["message", "finish_reason"][..]),
        ("message", &choice["message"], MESSAGE),
    ] {
        let unknown = extras(source, known);
        if !unknown.is_empty() {
            fields.insert(key.into(), Value::Object(unknown));
        }
    }
    if let Some(more) = response["choices"]
        .as_array()
        .and_then(|a| a.get(1..))
        .filter(|a| !a.is_empty())
    {
        fields.insert("other_choices".into(), Value::Array(more.to_vec()));
    }
    if !fields.is_empty() {
        envelope["provider_fields"] = Value::Object(fields);
    }
}

fn restore(value: &mut Value, known: &[&str], message: bool) -> Result<()> {
    let bad = || {
        invalid(
            "messages",
            "Use provider_fields from the answer without duplicating message or call fields.",
        )
    };
    let Some(object) = value.as_object_mut() else {
        return Ok(());
    };
    let Some(extra) = object.remove("provider_fields") else {
        return Ok(());
    };
    let Value::Object(mut fields) = extra else {
        return Err(bad());
    };
    if message {
        if fields.keys().any(|k| {
            !matches!(
                k.as_str(),
                "message" | "choice" | "response" | "other_choices"
            )
        }) {
            return Err(bad());
        }
        fields = match fields.remove("message") {
            None => return Ok(()),
            Some(Value::Object(fields)) => fields,
            _ => return Err(bad()),
        };
    }
    for (key, value) in fields {
        if known.contains(&key.as_str()) || object.contains_key(&key) {
            return Err(bad());
        }
        object.insert(key, value);
    }
    Ok(())
}

fn restore_message(message: &mut Value) -> Result<()> {
    restore(message, MESSAGE, true)?;
    if let Some(calls) = message.get_mut("tool_calls").and_then(Value::as_array_mut) {
        for call in calls {
            restore(call, CALL, false)?;
            if let Some(function) = call.get_mut("function") {
                restore(function, FUNCTION, false)?;
            }
        }
    }
    Ok(())
}

fn invalid(name: &str, detail: &str) -> Error {
    Error::InvalidArgument {
        name: name.into(),
        detail: detail.into(),
    }
}

pub(super) struct Chat<'a> {
    pub messages: Vec<Value>,
    pub tools: Option<Vec<Value>>,
    pub uses_tools: bool,
    pub prompt: Option<&'a str>,
    pub system: Option<&'a str>,
}

impl<'a> Chat<'a> {
    pub fn read(inv: &'a Invocation<'_>, json_face: bool) -> Result<Self> {
        let system = optional_str(inv, "system")?;
        let mut uses_tools = false;
        let history = optional_str(inv, "messages")?;
        let definitions_raw = optional_str(inv, "tools")?;
        if history.is_some() || definitions_raw.is_some() {
            let input_bytes = if let Some(raw) = history {
                raw.len()
            } else {
                inv.inline_str("prompt")
                    .or_else(|_| inv.inline_str("content"))
                    .map_or(0, str::len)
                    + system.map_or(0, str::len)
            };
            if input_bytes + definitions_raw.map_or(0, str::len) > 2 * 1024 * 1024 {
                return Err(invalid(
                    "messages",
                    "Reduce the input and tools to at most 2,097,152 bytes together.",
                ));
            }
        }
        let (messages, prompt) = if let Some(raw) = history {
            if system.is_some()
                || inv.request.args.contains_key("prompt")
                || inv.request.args.contains_key("content")
            {
                return Err(invalid(
                    "messages",
                    "use messages alone or use prompt with an optional system message",
                ));
            }
            let mut messages: Vec<Value> = serde_json::from_str(raw)
                .map_err(|_| invalid("messages", "use a JSON array of role and content objects"))?;
            if messages.is_empty() {
                return Err(invalid("messages", "include at least one message"));
            }
            if messages.len() > 256 {
                return Err(invalid(
                    "messages",
                    "Send at most 256 messages in one conversation.",
                ));
            }
            for message in &mut messages {
                restore_message(message)?;
                uses_tools |= validate_message(message)?;
            }
            (messages, None)
        } else {
            let prompt = inv
                .inline_str("prompt")
                .or_else(|_| inv.inline_str("content"))
                .map_err(|_| Error::MissingArgument("prompt".into()))?;
            let mut messages = Vec::new();
            if let Some(system) = system {
                messages.push(json!({"role":"system","content":system}));
            }
            messages.push(json!({"role":"user","content":prompt}));
            (messages, Some(prompt))
        };
        let tools = definitions_raw.map(definitions).transpose()?;
        if tools.as_ref().is_some_and(|list| !list.is_empty()) {
            if !json_face {
                return Err(invalid(
                    "tools",
                    "use as=application/json to receive tool calls",
                ));
            }
            uses_tools = true;
        }
        Ok(Self {
            messages,
            tools,
            uses_tools,
            prompt,
            system,
        })
    }
}

fn definitions(raw: &str) -> Result<Vec<Value>> {
    let bad = || {
        invalid(
            "tools",
            "use a JSON array of function definitions with type function, a function name \
             and an optional parameters object",
        )
    };
    let tools: Vec<Value> = serde_json::from_str(raw).map_err(|_| bad())?;
    if tools.len() > 64 {
        return Err(invalid(
            "tools",
            "Send at most 64 tools in one conversation.",
        ));
    }
    for tool in &tools {
        let function = &tool["function"];
        if tool["type"] != "function"
            || function["name"]
                .as_str()
                .is_none_or(|s| s.trim().is_empty())
            || function.get("parameters").is_some_and(|p| !p.is_object())
            || function.get("description").is_some_and(|d| !d.is_string())
        {
            return Err(bad());
        }
    }
    Ok(tools)
}

fn validate_message(message: &Value) -> Result<bool> {
    let role = message["role"].as_str();
    let has_calls = message.get("tool_calls").is_some();
    let tool = role == Some("tool");
    let refusal = role == Some("assistant") && message["refusal"].is_string();
    if !matches!(role, Some("system" | "user" | "assistant" | "tool"))
        || !(message["content"].is_string()
            || ((has_calls || refusal) && message["content"].is_null()))
        || message.get("function_call").is_some()
    {
        return Err(invalid(
            "messages",
            "use system, user, assistant or tool with text content. \
             Only an assistant with tool calls or a refusal can omit text.",
        ));
    }
    if has_calls
        && (role != Some("assistant")
            || calls(&message["tool_calls"]).is_none_or(|list| list.is_empty()))
    {
        return Err(invalid(
            "messages",
            "use assistant tool_calls with an ID, type function, name and argument string",
        ));
    }
    if tool != message.get("tool_call_id").is_some()
        || (tool
            && message["tool_call_id"]
                .as_str()
                .is_none_or(|s| s.trim().is_empty()))
    {
        return Err(invalid(
            "messages",
            "include a nonempty tool_call_id only on tool messages",
        ));
    }
    Ok(tool || has_calls)
}

pub(super) fn unsupported(provider: &str) -> Error {
    Error::Unsupported {
        verb: None,
        detail: format!(
            "Provider {provider} does not support tools for this model. \
             Choose a model with tools in urn:llm:models."
        ),
    }
}

pub(super) fn answer_calls(choice: &Value, json_face: bool) -> Result<Vec<ToolCall>> {
    let message = &choice["message"];
    let malformed = || {
        Error::Endpoint(
            "LLM returned incomplete tool calls. Use a provider that returns \
             function calls with IDs, names and argument strings."
                .into(),
        )
    };
    let calls = match &message["tool_calls"] {
        Value::Null => Vec::new(),
        value => calls(value).ok_or_else(malformed)?,
    };
    if (choice["finish_reason"] == "tool_calls" && calls.is_empty())
        || choice["finish_reason"] == "function_call"
        || !message["function_call"].is_null()
    {
        return Err(malformed());
    }
    if !calls.is_empty() && !json_face {
        return Err(Error::Unsupported {
            verb: None,
            detail: "The model returned tool calls. Use as=application/json to receive them."
                .into(),
        });
    }
    Ok(calls)
}

/// Keep only a structured reason. Scrub before truncating so a boundary
/// through a credential, address or quoted input cannot reveal its prefix.
pub(super) fn reason(
    response: &crate::Reply,
    chat: &Chat<'_>,
    credentials: &[String],
    base_url: &str,
) -> String {
    use regex_lite::Regex;
    use std::sync::LazyLock;

    static SENSITIVE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(concat!(
            r"(?i)\b(?:[a-z]+://|www\.)\S+",
            r"|\b(?:[\w-]+\.)+[\w-]+(?::\d+)?(?:/\S*)?",
            r"|\b[\w-]+:\d+\S*|\[?[a-f0-9]*:[a-f0-9:]*:[a-f0-9:]+\]?\S*",
            r"|\b(?:authorization|cookie|host|location|accept|referer|origin|apikey|[\w]+-[\w-]+)\s*[:=][^\r\n]*",
            r"|\b(?:bearer\s+|sk-)[^\s,;]+",
        ))
        .expect("valid provider error patterns")
    });
    let mut detail = crate::error_detail(response, &[], credentials);
    if detail.starts_with("unrecognized error body") {
        return "Check the provider's model and tool requirements.".into();
    }
    detail = SENSITIVE.replace_all(&detail, "[redacted]").into_owned();
    if let Ok(url) = url::Url::parse(base_url) {
        if let Some(host) = url.host_str() {
            detail = detail.replace(host, "[redacted]");
        }
    }

    // Mark matches in the visible prefix only. A large schema can contain
    // thousands of strings, so never rescan the entire error per string.
    // Look ahead by the needle length to cover echoes that cross the cut.
    const LIMIT: usize = 512;
    let end = detail
        .char_indices()
        .nth(LIMIT)
        .map_or(detail.len(), |(i, _)| i);
    let mut private = vec![false; end];
    let mut mark = |needle: &str| {
        if needle.is_empty() {
            return;
        }
        let mut bound = (end + needle.len()).min(detail.len());
        while !detail.is_char_boundary(bound) {
            bound -= 1;
        }
        for (start, _) in detail[..bound].match_indices(needle) {
            if start >= end {
                break;
            }
            private[start..end.min(start + needle.len())].fill(true);
        }
    };
    let mut values: Vec<_> = chat
        .messages
        .iter()
        .chain(chat.tools.iter().flatten())
        .collect();
    while let Some(value) = values.pop() {
        match value {
            Value::Object(fields) => values.extend(
                fields
                    .iter()
                    .filter(|(k, _)| !matches!(k.as_str(), "role" | "type"))
                    .map(|(_, v)| v),
            ),
            Value::Array(items) => values.extend(items),
            Value::String(text) => {
                mark(text);
                if text.contains(['"', '\\', '\n', '\r', '\t']) {
                    let escaped = serde_json::to_string(text).expect("a string serializes");
                    mark(&escaped[1..escaped.len() - 1]);
                }
            }
            _ => {}
        }
    }
    let mut safe = String::new();
    for (i, c) in detail[..end].char_indices() {
        if !private[i] {
            safe.push(if c.is_control() { ' ' } else { c });
        } else if i == 0 || !private[i - 1] {
            safe.push_str("[prompt]");
        }
    }
    safe.chars().take(LIMIT).collect()
}
