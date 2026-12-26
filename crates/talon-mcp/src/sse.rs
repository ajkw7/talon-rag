/// Incremental Server-Sent Events decoder yielding the data of `message` events.
///
/// Per the SSE standard, an event not terminated by a blank line is discarded.
/// The caller bounds memory by limiting the total bytes it feeds in.
#[derive(Default)]
pub(crate) struct SseDecoder {
    line: Vec<u8>,
    after_cr: bool,
    started: bool,
    event: Vec<u8>,
    data: Vec<u8>,
}

impl SseDecoder {
    pub(crate) fn feed(&mut self, bytes: &[u8]) -> Vec<Vec<u8>> {
        let mut events = Vec::new();
        for &byte in bytes {
            let follows_cr = std::mem::take(&mut self.after_cr);
            match byte {
                b'\n' if follows_cr => {}
                b'\n' | b'\r' => {
                    self.after_cr = byte == b'\r';
                    let line = std::mem::take(&mut self.line);
                    events.extend(self.end_line(&line));
                }
                _ => self.line.push(byte),
            }
        }
        events
    }

    fn end_line(&mut self, line: &[u8]) -> Option<Vec<u8>> {
        let line = if std::mem::replace(&mut self.started, true) {
            line
        } else {
            line.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(line)
        };
        if line.is_empty() {
            let event = std::mem::take(&mut self.event);
            let mut data = std::mem::take(&mut self.data);
            data.pop();
            let is_message = event.is_empty() || event == b"message";
            return (is_message && !data.is_empty()).then_some(data);
        }
        let (field, value) = match line.iter().position(|b| *b == b':') {
            Some(colon) => {
                let value = &line[colon + 1..];
                (&line[..colon], value.strip_prefix(b" ").unwrap_or(value))
            }
            None => (line, &[][..]),
        };
        match field {
            b"event" => self.event = value.to_vec(),
            b"data" => {
                self.data.extend_from_slice(value);
                self.data.push(b'\n');
            }
            _ => {}
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const STREAM: &[u8] = b"\xEF\xBB\xBF: comment\r\nid: 1\r\ndata: a\r\ndata:b\r\n\r\n\
        event: other\ndata: skipped\n\nevent: message\rdata: c\r\rdata:\n\ndata: cut off\n";

    #[test]
    fn decodes_events_regardless_of_chunking() {
        let expected = vec![b"a\nb".to_vec(), b"c".to_vec()];
        for size in 1..=STREAM.len() {
            let mut decoder = SseDecoder::default();
            let events: Vec<_> = STREAM
                .chunks(size)
                .flat_map(|chunk| decoder.feed(chunk))
                .collect();
            assert_eq!(events, expected, "chunk size {size}");
        }
    }
}
