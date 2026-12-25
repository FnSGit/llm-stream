use thiserror::Error;

#[derive(Debug, Error)]
pub enum StreamError {
    #[error("invalid UTF-8 in SSE stream: {0}")]
    InvalidUtf8(#[from] std::str::Utf8Error),

    #[error("invalid JSON in SSE stream: {source}")]
    Json {
        #[source]
        source: serde_json::Error,
    },

    #[error("stream error: {0}")]
    Provider(String),
}
