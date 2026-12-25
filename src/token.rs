/// Receives visible text deltas from a streaming model response.
///
/// Blanket-implemented for `FnMut(&str) + Send`, so callers can pass a closure
/// while libraries can provide a stateful sink.
pub trait TokenSink: Send {
    fn on_token(&mut self, token: &str);
}

impl<F> TokenSink for F
where
    F: FnMut(&str) + Send,
{
    fn on_token(&mut self, token: &str) {
        self(token);
    }
}
