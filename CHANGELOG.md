# Changelog

## Unreleased

- Added ordered `messages` and function `tools` to facade and provider asks. JSON answers return proposed `tool_calls` for the caller to handle under its own grant.
- Added per-call `token_limit` and a host-owned `TokenBudget` shared across asks with `space_with_budget`. Metered replies are buffered and count reported input and output tokens, including overruns.

- Tests: `tests/secret_key.rs` mounts the real secrets space beside llm in one kernel again, on ikigai-secret 0.6.0 (core 0.5); the test-only core 0.4 alias is gone.

## 0.22.0

- Moved to ikigai-core 0.5.7.
