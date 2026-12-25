//! Shared SSE parsing and incremental LLM response assembly.
//!
//! This crate intentionally has no HTTP, runtime, or provider SDK dependency.
//! Callers feed raw bytes into [`SseParser`], then pass decoded events to the
//! protocol accumulators or their own consumer.

pub mod accumulators;
pub mod error;
pub mod sse;
pub mod token;

pub use accumulators::{
    AnthropicStreamAccumulator, OpenAiChatAccumulator, ResponsesStreamAccumulator,
};
pub use error::StreamError;
pub use sse::{SseEvent, SseParser};
pub use token::TokenSink;

pub type Result<T, E = StreamError> = std::result::Result<T, E>;
