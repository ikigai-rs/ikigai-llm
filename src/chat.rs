//! OpenAI-compatible chat data. Only structured fields carry calls.
//! Content and function arguments are opaque text, never instructions to this crate.
use ikigai_core::{Error, Invocation, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::optional_str;

/// A proposed call in the JSON answer or an assistant history entry.
/// The caller decides whether it may execute it under its own grant.
#[derive(Debug, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToolCall {
    /// A function call and the ID to use in the corresponding tool message.
    Function {
        /// Provider's correlation ID.
        id: String,
        /// Function name and untrusted arguments.
        function: FunctionCall,
    },
}

/// The model's proposed arguments remain a string even when they resemble JSON.
#[derive(Debug, Deserialize, Serialize)]
pub struct FunctionCall {
    /// Name proposed by the model.
    pub name: String,
    /// Unvalidated argument text supplied by the model.
    pub arguments: String,
}

fn calls(value: &Value) -> Option<Vec<ToolCall>> {
    let calls: Vec<ToolCall> = serde_json::from_value(value.clone()).ok()?;
    calls
        .iter()
        .all(|ToolCall::Function { id, function }| {
            !id.trim().is_empty() && !function.name.trim().is_empty()
        })
        .then_some(calls)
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
    // Keep the legacy prompt redaction. Structured inputs can include private
    // values at arbitrary depth, so don't quote backend reasons for those.
    pub prompt: Option<&'a str>,
    pub system: Option<&'a str>,
}

impl<'a> Chat<'a> {
    pub fn read(inv: &'a Invocation<'_>, json_face: bool) -> Result<Self> {
        let system = optional_str(inv, "system")?;
        let mut uses_tools = false;
        let (messages, prompt) = if let Some(raw) = optional_str(inv, "messages")? {
            if system.is_some()
                || inv.request.args.contains_key("prompt")
                || inv.request.args.contains_key("content")
            {
                return Err(invalid(
                    "messages",
                    "use messages alone or use prompt with an optional system message",
                ));
            }
            let messages: Vec<Value> = serde_json::from_str(raw)
                .map_err(|_| invalid("messages", "use a JSON array of role and content objects"))?;
            if messages.is_empty() {
                return Err(invalid("messages", "include at least one message"));
            }
            for message in &messages {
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
        let tools = optional_str(inv, "tools")?.map(definitions).transpose()?;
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
    if !matches!(role, Some("system" | "user" | "assistant" | "tool"))
        || !(message["content"].is_string() || (has_calls && message["content"].is_null()))
        || message.get("function_call").is_some()
    {
        return Err(invalid(
            "messages",
            "use system, user, assistant or tool with text content. \
             Only an assistant making tool calls can omit text.",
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
