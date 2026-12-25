use crate::{Result, StreamError, TokenSink};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;

#[derive(Default)]
struct OpenAiToolCall {
    id: String,
    name: String,
    arguments: String,
}

/// Reconstructs an OpenAI Chat Completions response from SSE delta chunks.
#[derive(Default)]
pub struct OpenAiChatAccumulator {
    content: String,
    reasoning_content: Option<String>,
    tool_calls: BTreeMap<usize, OpenAiToolCall>,
    usage: Option<Value>,
    finish_reason: Option<Value>,
}

impl OpenAiChatAccumulator {
    /// Consumes one `data:` payload. Returns `true` for `[DONE]`.
    pub fn consume(&mut self, data: &str, on_token: &mut dyn TokenSink) -> Result<bool> {
        if data.trim() == "[DONE]" {
            return Ok(true);
        }
        let chunk = parse_json(data)?;
        if let Some(error) = chunk.get("error") {
            return Err(StreamError::Provider(error.to_string()));
        }
        if let Some(usage) = chunk.get("usage").filter(|value| !value.is_null()) {
            self.usage = Some(usage.clone());
        }
        let Some(choice) = chunk
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|choices| choices.first())
        else {
            return Ok(false);
        };
        if let Some(reason) = choice.get("finish_reason").filter(|value| !value.is_null()) {
            self.finish_reason = Some(reason.clone());
        }
        let Some(delta) = choice.get("delta") else {
            return Ok(false);
        };
        if let Some(reasoning) = delta.get("reasoning_content").and_then(Value::as_str) {
            self.reasoning_content
                .get_or_insert_with(String::new)
                .push_str(reasoning);
        }
        if let Some(content) = delta.get("content") {
            let text = match content {
                Value::String(text) => text.clone(),
                Value::Array(parts) => parts
                    .iter()
                    .filter_map(|part| part.get("text").and_then(Value::as_str))
                    .collect::<Vec<_>>()
                    .join(""),
                Value::Null => String::new(),
                other => other.to_string(),
            };
            if !text.is_empty() {
                on_token.on_token(&text);
                self.content.push_str(&text);
            }
        }
        if let Some(tool_calls) = delta.get("tool_calls").and_then(Value::as_array) {
            for (position, call) in tool_calls.iter().enumerate() {
                let index = call
                    .get("index")
                    .and_then(Value::as_u64)
                    .map_or(position, |index| index as usize);
                let entry = self.tool_calls.entry(index).or_default();
                if let Some(id) = call
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|id| !id.is_empty())
                {
                    entry.id = id.to_string();
                }
                if let Some(function) = call.get("function") {
                    if let Some(name) = function
                        .get("name")
                        .and_then(Value::as_str)
                        .filter(|name| !name.is_empty())
                    {
                        if entry.name.is_empty() {
                            entry.name = name.to_string();
                        } else if entry.name != name && !entry.name.ends_with(name) {
                            entry.name.push_str(name);
                        }
                    }
                    if let Some(arguments) = function.get("arguments").and_then(Value::as_str) {
                        entry.arguments.push_str(arguments);
                    }
                }
            }
        }
        Ok(false)
    }

    pub fn build_response(&self) -> Value {
        let mut message = Map::new();
        message.insert("role".into(), Value::String("assistant".into()));
        message.insert("content".into(), Value::String(self.content.clone()));
        if let Some(reasoning) = &self.reasoning_content {
            message.insert("reasoning_content".into(), Value::String(reasoning.clone()));
        }
        if !self.tool_calls.is_empty() {
            let calls = self
                .tool_calls
                .values()
                .map(|call| {
                    json!({
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": call.arguments
                        }
                    })
                })
                .collect::<Vec<_>>();
            message.insert("tool_calls".into(), Value::Array(calls));
        }
        let mut choice = Map::new();
        choice.insert("message".into(), Value::Object(message));
        if let Some(reason) = &self.finish_reason {
            choice.insert("finish_reason".into(), reason.clone());
        }
        let mut response = Map::new();
        response.insert("choices".into(), Value::Array(vec![Value::Object(choice)]));
        if let Some(usage) = &self.usage {
            response.insert("usage".into(), usage.clone());
        }
        Value::Object(response)
    }
}

enum AnthropicBlock {
    Text(String),
    ToolUse {
        id: String,
        name: String,
        input_json: String,
    },
    Thinking {
        thinking: String,
        signature: String,
    },
    Other(Value),
}

/// Reconstructs an Anthropic Messages response from SSE events.
#[derive(Default)]
pub struct AnthropicStreamAccumulator {
    blocks: BTreeMap<usize, AnthropicBlock>,
    usage: Map<String, Value>,
    stop_reason: Option<Value>,
}

impl AnthropicStreamAccumulator {
    pub fn consume(
        &mut self,
        event: Option<&str>,
        data: &str,
        on_token: &mut dyn TokenSink,
    ) -> Result<bool> {
        let value = parse_json(data)?;
        let kind = event
            .map(str::to_string)
            .or_else(|| {
                value
                    .get("type")
                    .and_then(Value::as_str)
                    .map(str::to_string)
            })
            .unwrap_or_default();
        match kind.as_str() {
            "message_start" => {
                if let Some(usage) = value
                    .get("message")
                    .and_then(|message| message.get("usage"))
                    .and_then(Value::as_object)
                {
                    for (key, value) in usage {
                        self.usage.insert(key.clone(), value.clone());
                    }
                }
            }
            "content_block_start" => {
                let index = value.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                let block = value.get("content_block").cloned().unwrap_or(Value::Null);
                let block_type = block.get("type").and_then(Value::as_str).unwrap_or("");
                let parsed = match block_type {
                    "text" => {
                        let text = block
                            .get("text")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string();
                        if !text.is_empty() {
                            on_token.on_token(&text);
                        }
                        AnthropicBlock::Text(text)
                    }
                    "tool_use" => AnthropicBlock::ToolUse {
                        id: block
                            .get("id")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string(),
                        name: block
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string(),
                        input_json: String::new(),
                    },
                    "thinking" => AnthropicBlock::Thinking {
                        thinking: block
                            .get("thinking")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string(),
                        signature: block
                            .get("signature")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string(),
                    },
                    _ => AnthropicBlock::Other(block),
                };
                self.blocks.insert(index, parsed);
            }
            "content_block_delta" => {
                let index = value.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                let delta = value.get("delta").cloned().unwrap_or(Value::Null);
                let delta_type = delta.get("type").and_then(Value::as_str).unwrap_or("");
                match self
                    .blocks
                    .entry(index)
                    .or_insert_with(|| AnthropicBlock::Other(Value::Null))
                {
                    AnthropicBlock::Text(text) => {
                        if let Some(chunk) = delta.get("text").and_then(Value::as_str) {
                            on_token.on_token(chunk);
                            text.push_str(chunk);
                        }
                    }
                    AnthropicBlock::ToolUse { input_json, .. } => {
                        if delta_type == "input_json_delta"
                            && let Some(partial) = delta.get("partial_json").and_then(Value::as_str)
                        {
                            input_json.push_str(partial);
                        }
                    }
                    AnthropicBlock::Thinking {
                        thinking,
                        signature,
                    } => {
                        if let Some(chunk) = delta.get("thinking").and_then(Value::as_str) {
                            thinking.push_str(chunk);
                        }
                        if let Some(chunk) = delta.get("signature").and_then(Value::as_str) {
                            signature.push_str(chunk);
                        }
                    }
                    AnthropicBlock::Other(_) => {}
                }
            }
            "message_delta" => {
                if let Some(reason) = value
                    .get("delta")
                    .and_then(|delta| delta.get("stop_reason"))
                    .filter(|reason| !reason.is_null())
                {
                    self.stop_reason = Some(reason.clone());
                }
                if let Some(usage) = value.get("usage").and_then(Value::as_object) {
                    for (key, value) in usage {
                        self.usage.insert(key.clone(), value.clone());
                    }
                }
            }
            "message_stop" => return Ok(true),
            "error" => return Err(StreamError::Provider(value.to_string())),
            _ => {}
        }
        Ok(false)
    }

    pub fn build_response(&self) -> Value {
        let content = self
            .blocks
            .values()
            .map(|block| match block {
                AnthropicBlock::Text(text) => json!({"type": "text", "text": text}),
                AnthropicBlock::ToolUse {
                    id,
                    name,
                    input_json,
                } => {
                    let input = if input_json.trim().is_empty() {
                        json!({})
                    } else {
                        serde_json::from_str::<Value>(input_json)
                            .ok()
                            .unwrap_or_else(|| json!({}))
                    };
                    json!({
                        "type": "tool_use",
                        "id": id,
                        "name": name,
                        "input": input
                    })
                }
                AnthropicBlock::Thinking {
                    thinking,
                    signature,
                } => {
                    let mut value = json!({"type": "thinking", "thinking": thinking});
                    if !signature.is_empty() {
                        value["signature"] = Value::String(signature.clone());
                    }
                    value
                }
                AnthropicBlock::Other(value) => value.clone(),
            })
            .collect::<Vec<_>>();
        let mut response = Map::new();
        response.insert("content".into(), Value::Array(content));
        if let Some(reason) = &self.stop_reason {
            response.insert("stop_reason".into(), reason.clone());
        }
        if !self.usage.is_empty() {
            response.insert("usage".into(), Value::Object(self.usage.clone()));
        }
        Value::Object(response)
    }
}

enum ResponsesItem {
    Message(String),
    FunctionCall {
        call_id: String,
        name: String,
        arguments: String,
    },
}

/// Reconstructs an OpenAI Responses API response from SSE events.
#[derive(Default)]
pub struct ResponsesStreamAccumulator {
    items: BTreeMap<usize, ResponsesItem>,
    usage: Option<Value>,
    completed: Option<Value>,
}

impl ResponsesStreamAccumulator {
    pub fn consume(&mut self, data: &str, on_token: &mut dyn TokenSink) -> Result<bool> {
        if data.trim() == "[DONE]" {
            return Ok(true);
        }
        let value = parse_json(data)?;
        let kind = value.get("type").and_then(Value::as_str).unwrap_or("");
        match kind {
            "response.output_text.delta" => {
                if let Some(delta) = value.get("delta").and_then(Value::as_str) {
                    on_token.on_token(delta);
                    let index = value
                        .get("output_index")
                        .and_then(Value::as_u64)
                        .unwrap_or(0) as usize;
                    match self
                        .items
                        .entry(index)
                        .or_insert_with(|| ResponsesItem::Message(String::new()))
                    {
                        ResponsesItem::Message(text) => text.push_str(delta),
                        ResponsesItem::FunctionCall { .. } => {}
                    }
                }
            }
            "response.output_item.added" | "response.output_item.done" => {
                if let Some(item) = value.get("item") {
                    let index = value
                        .get("output_index")
                        .and_then(Value::as_u64)
                        .unwrap_or(0) as usize;
                    let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
                    match item_type {
                        "message" => {
                            let text = item
                                .get("content")
                                .and_then(Value::as_array)
                                .map(|parts| {
                                    parts
                                        .iter()
                                        .filter_map(|part| part.get("text").and_then(Value::as_str))
                                        .collect::<Vec<_>>()
                                        .join("")
                                })
                                .unwrap_or_default();
                            if !text.is_empty() {
                                self.items.insert(index, ResponsesItem::Message(text));
                            }
                        }
                        "function_call" => {
                            let arguments = item
                                .get("arguments")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_string();
                            self.items.insert(
                                index,
                                ResponsesItem::FunctionCall {
                                    call_id: item
                                        .get("call_id")
                                        .and_then(Value::as_str)
                                        .unwrap_or_default()
                                        .to_string(),
                                    name: item
                                        .get("name")
                                        .and_then(Value::as_str)
                                        .unwrap_or_default()
                                        .to_string(),
                                    arguments,
                                },
                            );
                        }
                        _ => {}
                    }
                }
            }
            "response.function_call_arguments.delta" => {
                if let Some(delta) = value.get("delta").and_then(Value::as_str) {
                    let index = value
                        .get("output_index")
                        .and_then(Value::as_u64)
                        .unwrap_or(0) as usize;
                    match self
                        .items
                        .entry(index)
                        .or_insert_with(|| ResponsesItem::FunctionCall {
                            call_id: String::new(),
                            name: String::new(),
                            arguments: String::new(),
                        }) {
                        ResponsesItem::FunctionCall { arguments, .. } => arguments.push_str(delta),
                        ResponsesItem::Message(_) => {}
                    }
                }
            }
            "response.completed" => {
                if let Some(response) = value.get("response") {
                    self.usage = response.get("usage").cloned().or(self.usage.clone());
                    self.completed = Some(response.clone());
                }
                return Ok(true);
            }
            "response.failed" | "response.error" | "error" => {
                return Err(StreamError::Provider(value.to_string()));
            }
            _ => {}
        }
        Ok(false)
    }

    pub fn build_response(&self) -> Value {
        if let Some(response) = &self.completed {
            return response.clone();
        }
        let output = self
            .items
            .values()
            .map(|item| match item {
                ResponsesItem::Message(text) => json!({
                    "type": "message",
                    "content": [{"type": "output_text", "text": text}]
                }),
                ResponsesItem::FunctionCall {
                    call_id,
                    name,
                    arguments,
                } => json!({
                    "type": "function_call",
                    "call_id": call_id,
                    "name": name,
                    "arguments": arguments
                }),
            })
            .collect::<Vec<_>>();
        let mut response = Map::new();
        response.insert("output".into(), Value::Array(output));
        if let Some(usage) = &self.usage {
            response.insert("usage".into(), usage.clone());
        }
        Value::Object(response)
    }
}

fn parse_json(data: &str) -> Result<Value> {
    serde_json::from_str(data).map_err(|source| StreamError::Json { source })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn openai_accumulates_split_tool_arguments() {
        let mut accumulator = OpenAiChatAccumulator::default();
        accumulator
            .consume(
                &json!({"choices": [{"delta": {"content": "hello"}}]}).to_string(),
                &mut |_: &str| {},
            )
            .unwrap();
        accumulator
            .consume(
                &json!({"choices": [{"delta": {"tool_calls": [{
                    "index": 0, "id": "call_1",
                    "function": {"name": "bash", "arguments": "{\"command\":"}
                }]}}]})
                .to_string(),
                &mut |_: &str| {},
            )
            .unwrap();
        accumulator
            .consume(
                &json!({"choices": [{"delta": {"tool_calls": [{
                    "index": 0, "function": {"arguments": "\"echo hi\"}"}
                }]}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}})
                    .to_string(),
                &mut |_: &str| {},
            )
            .unwrap();
        let response = accumulator.build_response();
        assert_eq!(response["choices"][0]["message"]["content"], "hello");
        assert_eq!(
            response["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
            "{\"command\":\"echo hi\"}"
        );
    }

    #[test]
    fn anthropic_accumulates_text_and_tool_use() {
        let mut accumulator = AnthropicStreamAccumulator::default();
        for event in [
            json!({"type": "message_start", "message": {"usage": {"input_tokens": 1, "output_tokens": 0}}}),
            json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hello"}}),
            json!({"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "toolu_1", "name": "bash", "input": {}}}),
            json!({"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": "{\"command\":\"echo hi\"}"}}),
            json!({"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 1}}),
        ] {
            accumulator
                .consume(
                    event["type"].as_str(),
                    &event.to_string(),
                    &mut |_: &str| {},
                )
                .unwrap();
        }
        let response = accumulator.build_response();
        assert_eq!(response["content"][0]["text"], "hello");
        assert_eq!(response["content"][1]["input"]["command"], "echo hi");
    }

    #[test]
    fn responses_uses_completed_response_when_present() {
        let completed = json!({
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "hello"}]}],
            "usage": {"input_tokens": 1, "output_tokens": 1}
        });
        let mut accumulator = ResponsesStreamAccumulator::default();
        assert!(
            accumulator
                .consume(
                    &json!({"type": "response.completed", "response": completed}).to_string(),
                    &mut |_: &str| {},
                )
                .unwrap()
        );
        assert_eq!(accumulator.build_response(), completed);
    }
}
