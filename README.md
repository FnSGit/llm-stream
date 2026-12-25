# llm-stream

Shared SSE parsing and incremental LLM response assembly for Rust clients and proxies.

## Scope

- Byte-oriented `SseParser` with lossless UTF-8 chunk handling, multiline `data:`, comments, and `[DONE]`.
- `TokenSink` for visible text deltas.
- Incremental response assemblers for OpenAI Chat Completions, Anthropic Messages, and OpenAI Responses.

No HTTP client, async runtime, provider SDK, or server framework dependency.

## Example

```rust
use llm_stream::{OpenAiChatAccumulator, SseParser};

let mut parser = SseParser::new();
let mut response = OpenAiChatAccumulator::default();
let (events, done) = parser.feed(b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n")?;
for event in events {
    response.consume(&event.data, &mut |token| print!("{token}"))?;
}
let _ = done;
let _ = response.build_response();
```

## Development

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test
```
