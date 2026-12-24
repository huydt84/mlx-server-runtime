//! OpenAI-compatible `POST /v1/audio/speech`: request validation and worker
//! response decoding.
//!
//! Error messages never repeat the input text, so they are safe to log.

use mlx_runtime_protocol::{SpeechFormat, SpeechRequest, SpeechResponse};
use serde_json::{Map, Value};
use std::sync::atomic::{AtomicU64, Ordering};

static SPEECH_REQUEST_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Longest accepted `input`, in Unicode characters.
pub(crate) const MAX_INPUT_CHARACTERS: usize = 4_096;

/// Largest accepted request body. It is far above the size of a valid request,
/// so a text that is only too long still gets a 400 that names the limit.
pub(crate) const MAX_SPEECH_BODY_BYTES: usize = 1024 * 1024;

/// An encoded clip ready to send to the client.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SpeechClip {
    pub content_type: &'static str,
    pub audio: Vec<u8>,
}

/// Reports whether a request line targets the speech endpoint.
pub(crate) fn is_speech_route(request_line: &str) -> bool {
    request_line.starts_with("POST /v1/audio/speech ")
}

/// Validates the JSON body of a speech request and builds the worker request.
pub(crate) fn parse_speech_request(body: &[u8]) -> Result<SpeechRequest, String> {
    let payload: Value = serde_json::from_slice(body).map_err(|err| {
        format!(
            "request body is not valid JSON (line {}, column {})",
            err.line(),
            err.column()
        )
    })?;
    let fields = payload
        .as_object()
        .ok_or("request body must be a JSON object")?;

    let model = required_string(fields, "model")?;
    let input = required_string(fields, "input")?;
    let voice = required_string(fields, "voice")?;
    let characters = input.chars().count();
    if characters > MAX_INPUT_CHARACTERS {
        return Err(format!(
            "field 'input' has {characters} characters; the maximum is {MAX_INPUT_CHARACTERS}"
        ));
    }
    let response_format = match optional_string(fields, "response_format")? {
        None | Some("opus") => SpeechFormat::Opus,
        Some("wav") => SpeechFormat::Wav,
        Some(_) => return Err("unsupported response_format: must be opus or wav".to_string()),
    };
    let language = optional_string(fields, "language")?.map(str::to_ascii_lowercase);

    Ok(SpeechRequest {
        request_id: format!(
            "speech-{}",
            SPEECH_REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed)
        ),
        model: model.to_string(),
        input: input.to_string(),
        voice: voice.to_string(),
        language,
        response_format,
    })
}

fn optional_string<'a>(
    fields: &'a Map<String, Value>,
    name: &str,
) -> Result<Option<&'a str>, String> {
    match fields.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) if value.trim().is_empty() => Ok(None),
        Some(Value::String(value)) => Ok(Some(value)),
        Some(_) => Err(format!("field '{name}' must be a string")),
    }
}

fn required_string<'a>(fields: &'a Map<String, Value>, name: &str) -> Result<&'a str, String> {
    optional_string(fields, name)?
        .ok_or_else(|| format!("field '{name}' is required and must not be empty"))
}

/// Decodes the worker's clip and names its content type.
pub(crate) fn decode_clip(response: &SpeechResponse, format: SpeechFormat) -> Option<SpeechClip> {
    let audio = base64_decode(&response.audio_base64)?;
    if audio.is_empty() {
        return None;
    }
    Some(SpeechClip {
        content_type: match format {
            SpeechFormat::Opus => "audio/ogg",
            SpeechFormat::Wav => "audio/wav",
        },
        audio,
    })
}

/// Decodes padded standard base64 (RFC 4648 section 4).
fn base64_decode(encoded: &str) -> Option<Vec<u8>> {
    let bytes = encoded.as_bytes();
    if !bytes.len().is_multiple_of(4) {
        return None;
    }
    let padding = bytes.iter().rev().take_while(|byte| **byte == b'=').count();
    if padding > 2 {
        return None;
    }
    let symbols = &bytes[..bytes.len() - padding];
    let mut output = Vec::with_capacity(bytes.len() / 4 * 3);
    for chunk in symbols.chunks(4) {
        let mut group = 0_u32;
        for position in 0..4 {
            let sextet = match chunk.get(position) {
                Some(symbol) => base64_sextet(*symbol)?,
                None => 0,
            };
            group = (group << 6) | u32::from(sextet);
        }
        let decoded = [(group >> 16) as u8, (group >> 8) as u8, group as u8];
        output.extend_from_slice(&decoded[..chunk.len() * 6 / 8]);
    }
    Some(output)
}

fn base64_sextet(symbol: u8) -> Option<u8> {
    match symbol {
        b'A'..=b'Z' => Some(symbol - b'A'),
        b'a'..=b'z' => Some(symbol - b'a' + 26),
        b'0'..=b'9' => Some(symbol - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::base64_encode;
    use serde_json::json;

    fn parse(body: Value) -> Result<SpeechRequest, String> {
        parse_speech_request(body.to_string().as_bytes())
    }

    #[test]
    fn builds_worker_request_with_defaults() {
        let request = parse(json!({
            "model": "tts", "input": "Xin chào.", "voice": "F1", "language": "VI"
        }))
        .unwrap();
        assert_eq!(request.model, "tts");
        assert_eq!(request.input, "Xin chào.");
        assert_eq!(request.voice, "F1");
        assert_eq!(request.language.as_deref(), Some("vi"));
        assert_eq!(request.response_format, SpeechFormat::Opus);
        assert!(request.request_id.starts_with("speech-"));
    }

    #[test]
    fn accepts_wav_and_a_missing_language() {
        let request = parse(json!({
            "model": "tts", "input": "Hi.", "voice": "F1", "response_format": "wav"
        }))
        .unwrap();
        assert_eq!(request.response_format, SpeechFormat::Wav);
        assert_eq!(request.language, None);
    }

    #[test]
    fn input_limit_counts_characters_not_bytes() {
        let body =
            |count: usize| json!({"model": "tts", "voice": "F1", "input": "あ".repeat(count)});
        assert!(parse(body(MAX_INPUT_CHARACTERS)).is_ok());
        let error = parse(body(MAX_INPUT_CHARACTERS + 1)).unwrap_err();
        assert!(error.contains("4097 characters"), "{error}");
        assert!(!error.contains('あ'));
    }

    #[test]
    fn rejections_name_the_field_and_never_the_input() {
        let cases = [
            (json!({"input": "secret", "voice": "F1"}), "'model'"),
            (json!({"model": "tts", "voice": "F1"}), "'input'"),
            (
                json!({"model": "tts", "input": " \n", "voice": "F1"}),
                "'input'",
            ),
            (json!({"model": "tts", "input": "secret"}), "'voice'"),
            (
                json!({"model": "tts", "input": ["secret"], "voice": "F1"}),
                "'input' must be a string",
            ),
            (
                json!({"model": "tts", "input": "secret", "voice": "F1", "response_format": "mp3"}),
                "response_format",
            ),
            (json!(["secret"]), "JSON object"),
        ];
        for (body, expected) in cases {
            let error = parse(body).unwrap_err();
            assert!(error.contains(expected), "{error}");
            assert!(!error.contains("secret"), "{error}");
        }
        let error = parse_speech_request(b"{\"input\": \"secret\" oops").unwrap_err();
        assert!(error.contains("not valid JSON"), "{error}");
        assert!(!error.contains("secret"), "{error}");
    }

    #[test]
    fn base64_decode_reverses_encode() {
        for length in 0..=9_u8 {
            let data: Vec<u8> = (0..length).map(|value| value.wrapping_mul(91)).collect();
            assert_eq!(base64_decode(&base64_encode(&data)), Some(data));
        }
        for invalid in ["A", "AAA", "A===", "====", "AA A", "AA=A"] {
            assert_eq!(base64_decode(invalid), None, "{invalid}");
        }
    }

    #[test]
    fn clip_content_type_follows_the_format() {
        let response = |audio: &[u8]| SpeechResponse {
            request_id: "speech-1".to_string(),
            model: "tts".to_string(),
            audio_base64: base64_encode(audio),
            duration: 1.0,
            inference_latency_ms: None,
            audio_encode_latency_ms: None,
        };
        let clip = decode_clip(&response(b"OggS\xff"), SpeechFormat::Opus).unwrap();
        assert_eq!(clip.content_type, "audio/ogg");
        assert_eq!(clip.audio, b"OggS\xff");
        let clip = decode_clip(&response(b"RIFF"), SpeechFormat::Wav).unwrap();
        assert_eq!(clip.content_type, "audio/wav");
        assert_eq!(decode_clip(&response(b""), SpeechFormat::Opus), None);
    }
}
