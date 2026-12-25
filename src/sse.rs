use crate::{Result, StreamError};
use std::borrow::Cow;

/// One Server-Sent Events frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SseEvent {
    pub event: Option<String>,
    pub data: String,
}

/// Incremental SSE parser with the same byte-oriented contract used by Sextant.
///
/// `feed` accepts arbitrary TCP chunk boundaries, including splits inside a
/// multi-byte UTF-8 sequence. A blank line terminates an event; multiple `data:`
/// lines are joined with `\n`. `[DONE]` is consumed as a sentinel and not emitted.
#[derive(Default)]
pub struct SseParser {
    pending_bytes: Vec<u8>,
    buffer: String,
    event_type: Option<String>,
    data_lines: Vec<String>,
    done: bool,
}

impl SseParser {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed raw bytes and return `(events, done)`.
    pub fn feed(&mut self, chunk: &[u8]) -> Result<(Vec<SseEvent>, bool)> {
        if self.done {
            return Ok((Vec::new(), true));
        }
        let combined: Cow<'_, [u8]> = if self.pending_bytes.is_empty() {
            Cow::Borrowed(chunk)
        } else {
            let mut bytes = Vec::with_capacity(self.pending_bytes.len() + chunk.len());
            bytes.extend_from_slice(&self.pending_bytes);
            bytes.extend_from_slice(chunk);
            self.pending_bytes.clear();
            Cow::Owned(bytes)
        };
        let text: Cow<'_, str> = match std::str::from_utf8(&combined) {
            Ok(text) => Cow::Borrowed(text),
            Err(error) if error.error_len().is_none() => {
                self.pending_bytes
                    .extend_from_slice(&combined[error.valid_up_to()..]);
                Cow::Borrowed(
                    std::str::from_utf8(&combined[..error.valid_up_to()])
                        .expect("valid_up_to prefix is valid UTF-8"),
                )
            }
            Err(error) => return Err(StreamError::InvalidUtf8(error)),
        };
        self.buffer.push_str(&text);

        let mut events = Vec::new();
        while let Some(newline) = self.buffer.find('\n') {
            let line = self.buffer[..newline].trim_end_matches('\r').to_string();
            self.buffer = self.buffer[newline + 1..].to_string();
            if line.is_empty() {
                if !self.data_lines.is_empty() {
                    let data = self.data_lines.join("\n");
                    let event = SseEvent {
                        event: self.event_type.take(),
                        data,
                    };
                    if event.data == "[DONE]" {
                        self.done = true;
                        self.data_lines.clear();
                        return Ok((events, true));
                    }
                    events.push(event);
                    self.data_lines.clear();
                }
                self.event_type = None;
                continue;
            }
            if line.starts_with(':') {
                continue;
            }
            let (field, value) = match line.split_once(':') {
                Some((field, value)) => (field, value.strip_prefix(' ').unwrap_or(value)),
                None => (line.as_str(), ""),
            };
            match field {
                "event" => self.event_type = Some(value.to_string()),
                "data" => self.data_lines.push(value.to_string()),
                _ => {}
            }
        }
        Ok((events, false))
    }

    /// Flush an event that was not terminated by a blank line.
    pub fn flush(&mut self) -> Option<SseEvent> {
        if self.data_lines.is_empty() {
            self.event_type = None;
            return None;
        }
        let data = self.data_lines.join("\n");
        self.data_lines.clear();
        Some(SseEvent {
            event: self.event_type.take(),
            data,
        })
    }

    pub fn is_done(&self) -> bool {
        self.done
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_data_event_and_done() {
        let mut parser = SseParser::new();
        let (events, done) = parser
            .feed(b"event: message_start\ndata: {\"type\":\"message_start\"}\n\ndata: [DONE]\n\n")
            .unwrap();
        assert!(done);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].event.as_deref(), Some("message_start"));
        assert_eq!(events[0].data, "{\"type\":\"message_start\"}");
    }

    #[test]
    fn done_sentinel_is_not_emitted() {
        let mut parser = SseParser::new();
        let (events, done) = parser.feed(b"data: [DONE]\n\n").unwrap();
        assert!(done);
        assert!(events.is_empty());
        assert!(parser.is_done());
    }

    #[test]
    fn multiline_data_comments_and_space_preservation() {
        let mut parser = SseParser::new();
        let (events, done) = parser
            .feed(b": keepalive\nevent: ping\ndata: first\ndata:  second\n\n")
            .unwrap();
        assert!(!done);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].event.as_deref(), Some("ping"));
        assert_eq!(events[0].data, "first\n second");
    }

    #[test]
    fn utf8_split_at_every_byte_boundary_is_lossless() {
        let payload = "event: message_start\ndata: {\"text\":\"你好，世界🌍\"}\n\n";
        let bytes = payload.as_bytes();
        let (whole, _) = SseParser::new().feed(bytes).unwrap();
        for split in 1..bytes.len() {
            let mut parser = SseParser::new();
            let (mut first, _) = parser.feed(&bytes[..split]).unwrap();
            let (second, _) = parser.feed(&bytes[split..]).unwrap();
            first.extend(second);
            assert_eq!(first, whole, "split at byte {split}");
        }
    }

    #[test]
    fn invalid_utf8_is_an_error() {
        assert!(SseParser::new().feed(b"data: \xff\xfe\n\n").is_err());
    }

    #[test]
    fn flush_emits_unterminated_event() {
        let mut parser = SseParser::new();
        parser.feed(b"data: hello\n").unwrap();
        assert_eq!(parser.flush().unwrap().data, "hello");
        assert!(parser.flush().is_none());
    }

    #[test]
    fn accumulators_round_trip_protocol_examples() {
        let mut chat = crate::OpenAiChatAccumulator::default();
        assert!(
            !chat
                .consume(
                    &json!({
                        "choices": [{"delta": {"content": "hi", "tool_calls": [{
                            "index": 0, "id": "call_1",
                            "function": {"name": "bash", "arguments": "{\"command\":\"echo hi\"}"}
                        }]}, "finish_reason": "tool_calls"}],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1}
                    })
                    .to_string(),
                    &mut |_: &str| {},
                )
                .unwrap()
        );
        let response = chat.build_response();
        assert_eq!(response["choices"][0]["message"]["content"], "hi");
        assert_eq!(
            response["choices"][0]["message"]["tool_calls"][0]["id"],
            "call_1"
        );
    }
}
