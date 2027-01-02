# Changelog

## Unreleased

- Added ordered `messages` and function `tools` to facade and provider asks. JSON answers return proposed `tool_calls`, provider fields and model refusals. The caller handles calls under its own grant.
- Added per-call `token_limit` and a host-owned `TokenBudget` shared across asks with `space_with_budget`. Concurrent calls hold an input estimate plus a configurable reply limit. Unused tokens return to the run, paid answers report overruns, and exhausted runs return `OverBudget`.
- Preserved positional and piped prompts.
- Raised the minimum Rust version to 1.89 because the engine and resolver used to test positional and piped prompts require it.
- Return paid answers with an estimated charge when usage is missing or zero. Conversation JSON keeps the finish reason and provider fields when the model stops before producing text.
- Limited conversation size and included bounded, filtered provider reasons in errors.
- Tests: `tests/secret_key.rs` mounts the real secrets space beside llm in one kernel again, on ikigai-secret 0.6.0 (core 0.5); the test-only core 0.4 alias is gone.

## 0.22.0

- Moved to ikigai-core 0.5.7.
