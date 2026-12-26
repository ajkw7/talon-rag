use tokio::io::{AsyncBufRead, AsyncBufReadExt};

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Frame {
    Line(Vec<u8>),
    /// A line over the limit. It was discarded up to and including its newline.
    TooLong,
    Eof,
}

/// Newline-delimited reader that never buffers more than `max_bytes` of a line.
///
/// Partial lines are kept in `self`, so dropping a pending `next_frame` future
/// loses no data and the next call continues where it stopped.
pub(crate) struct LineReader<R> {
    reader: R,
    line: Vec<u8>,
    discarding: bool,
    max_bytes: usize,
}

impl<R: AsyncBufRead + Unpin> LineReader<R> {
    pub(crate) fn new(reader: R, max_bytes: usize) -> Self {
        Self {
            reader,
            line: Vec::new(),
            discarding: false,
            max_bytes,
        }
    }

    pub(crate) async fn next_frame(&mut self) -> std::io::Result<Frame> {
        loop {
            // The only await point; everything below updates the state synchronously.
            let chunk = self.reader.fill_buf().await?;
            if chunk.is_empty() {
                if std::mem::take(&mut self.discarding) {
                    return Ok(Frame::TooLong);
                }
                if self.line.is_empty() {
                    return Ok(Frame::Eof);
                }
                return Ok(Frame::Line(std::mem::take(&mut self.line)));
            }

            let newline = chunk.iter().position(|b| *b == b'\n');
            let part = &chunk[..newline.unwrap_or(chunk.len())];
            if !self.discarding {
                if self.line.len() + part.len() > self.max_bytes {
                    self.discarding = true;
                    self.line = Vec::new();
                } else {
                    self.line.extend_from_slice(part);
                }
            }
            let consumed = newline.map_or(chunk.len(), |at| at + 1);
            self.reader.consume(consumed);

            if newline.is_some() {
                if std::mem::take(&mut self.discarding) {
                    return Ok(Frame::TooLong);
                }
                return Ok(Frame::Line(std::mem::take(&mut self.line)));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use tokio::io::{AsyncWriteExt, BufReader};

    use super::*;

    #[tokio::test]
    async fn oversized_lines_are_skipped_without_being_buffered() -> std::io::Result<()> {
        let mut input = vec![b'x'; 10_000];
        input.extend_from_slice(b"\n12345678\n123456789\nlast");
        let mut lines = LineReader::new(BufReader::with_capacity(4, input.as_slice()), 8);
        assert_eq!(lines.next_frame().await?, Frame::TooLong);
        assert!(lines.line.capacity() <= 16);
        assert_eq!(lines.next_frame().await?, Frame::Line(b"12345678".to_vec()));
        assert_eq!(lines.next_frame().await?, Frame::TooLong);
        assert_eq!(lines.next_frame().await?, Frame::Line(b"last".to_vec()));
        assert_eq!(lines.next_frame().await?, Frame::Eof);
        Ok(())
    }

    #[tokio::test]
    async fn cancelling_a_read_mid_line_keeps_the_partial_line() -> std::io::Result<()> {
        let (mut tx, rx) = tokio::io::duplex(64);
        let mut lines = LineReader::new(BufReader::new(rx), 64);
        tx.write_all(b"hel").await?;
        let cancelled = tokio::time::timeout(Duration::from_millis(50), lines.next_frame()).await;
        assert!(cancelled.is_err());
        tx.write_all(b"lo\n").await?;
        assert_eq!(lines.next_frame().await?, Frame::Line(b"hello".to_vec()));
        Ok(())
    }
}
