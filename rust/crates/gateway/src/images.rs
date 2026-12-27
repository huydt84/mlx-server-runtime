//! OpenAI-compatible `POST /v1/images/generations` and `POST /v1/images/edits`:
//! request validation and response rendering.
//!
//! Error messages never repeat the prompt, so they are safe to log.

use crate::audio::{base64_encode, multipart_boundary, parse_multipart};
use crate::request_fields::{optional_positive, optional_string, parse_object, required_string};
use mlx_runtime_protocol::{ImageRequest, ImageResponse};
use serde_json::{json, Map, Value};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static IMAGE_REQUEST_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Longest accepted `prompt`, in Unicode characters.
pub(crate) const MAX_PROMPT_CHARACTERS: usize = 8_192;

/// Largest accepted body of a generation request.
pub(crate) const MAX_GENERATION_BODY_BYTES: usize = 1024 * 1024;

/// Largest accepted body of an edit request, reference images included.
pub(crate) const MAX_EDIT_BODY_BYTES: usize = 32 * 1024 * 1024;

const MAX_IMAGES: u32 = 4;
const MAX_REFERENCES: usize = 4;
const MAX_STEPS: u32 = 50;
const MIN_SIDE: u32 = 256;
const MAX_SIDE: u32 = 2_048;
const SIDE_MULTIPLE: u32 = 16;

/// What an image request starts from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ImageTask {
    Generate,
    Edit,
}

impl ImageTask {
    /// Maps a request line to the image task it serves, if any.
    pub(crate) fn from_request_line(request_line: &str) -> Option<Self> {
        if request_line.starts_with("POST /v1/images/generations ") {
            Some(Self::Generate)
        } else if request_line.starts_with("POST /v1/images/edits ") {
            Some(Self::Edit)
        } else {
            None
        }
    }

    /// Largest accepted request body.
    pub(crate) fn max_body_bytes(self) -> usize {
        match self {
            Self::Generate => MAX_GENERATION_BODY_BYTES,
            Self::Edit => MAX_EDIT_BODY_BYTES,
        }
    }

    /// Validates a request body and builds the worker request.
    pub(crate) fn parse(
        self,
        content_type: Option<&str>,
        body: &[u8],
    ) -> Result<ImageRequest, String> {
        match self {
            Self::Generate => build_request(&parse_object(body)?, Vec::new()),
            Self::Edit => parse_edit(content_type, body),
        }
    }
}

fn parse_edit(content_type: Option<&str>, body: &[u8]) -> Result<ImageRequest, String> {
    let boundary = multipart_boundary(content_type).map_err(|error| error.message)?;
    let parts = parse_multipart(body, &boundary).map_err(|error| error.message)?;
    let mut fields = Map::new();
    let mut references = Vec::new();
    for part in &parts {
        match part.name.as_str() {
            "image" | "image[]" if part.data.is_empty() => {
                return Err("an uploaded reference image is empty".to_string());
            }
            "image" | "image[]" => references.push(base64_encode(part.data)),
            "mask" => return Err("field 'mask' is not supported".to_string()),
            name => {
                let text = std::str::from_utf8(part.data)
                    .map_err(|_| format!("field '{name}' must be UTF-8"))?;
                fields.insert(name.to_string(), form_value(name, text));
            }
        }
    }
    if references.is_empty() {
        return Err("form field 'image' is required".to_string());
    }
    if references.len() > MAX_REFERENCES {
        return Err(format!(
            "{} reference images were sent; the maximum is {MAX_REFERENCES}",
            references.len()
        ));
    }
    build_request(&fields, references)
}

/// Returns a form field as the JSON value the same field has in a generation
/// request, so that one set of rules covers both endpoints.
fn form_value(name: &str, text: &str) -> Value {
    match (name, text.trim().parse::<u64>()) {
        ("n" | "steps" | "seed", Ok(number)) => json!(number),
        _ => json!(text),
    }
}

fn build_request(
    fields: &Map<String, Value>,
    references_base64: Vec<String>,
) -> Result<ImageRequest, String> {
    let model = required_string(fields, "model")?;
    let prompt = required_string(fields, "prompt")?;
    let characters = prompt.chars().count();
    if characters > MAX_PROMPT_CHARACTERS {
        return Err(format!(
            "field 'prompt' has {characters} characters; the maximum is {MAX_PROMPT_CHARACTERS}"
        ));
    }
    for (name, supported) in [("response_format", "b64_json"), ("output_format", "png")] {
        if optional_string(fields, name)?.is_some_and(|value| value != supported) {
            return Err(format!("unsupported {name}: must be {supported}"));
        }
    }
    let size = optional_string(fields, "size")?
        .filter(|size| *size != "auto")
        .map(parse_size)
        .transpose()?;
    Ok(ImageRequest {
        request_id: format!(
            "image-{}",
            IMAGE_REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed)
        ),
        model: model.to_string(),
        prompt: prompt.to_string(),
        width: size.map(|(width, _)| width),
        height: size.map(|(_, height)| height),
        steps: bounded(fields, "steps", MAX_STEPS)?,
        seed: parse_seed(fields)?,
        count: bounded(fields, "n", MAX_IMAGES)?.unwrap_or(1),
        references_base64,
    })
}

fn bounded(fields: &Map<String, Value>, name: &str, maximum: u32) -> Result<Option<u32>, String> {
    match optional_positive(fields, name)? {
        Some(value) if value > maximum => Err(format!("field '{name}' must be at most {maximum}")),
        value => Ok(value),
    }
}

fn parse_seed(fields: &Map<String, Value>) -> Result<Option<u32>, String> {
    match fields.get("seed") {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_u64()
            .and_then(|seed| u32::try_from(seed).ok())
            .map(Some)
            .ok_or_else(|| format!("field 'seed' must be an integer from 0 to {}", u32::MAX)),
    }
}

fn parse_size(size: &str) -> Result<(u32, u32), String> {
    let is_valid =
        |side: &u32| (MIN_SIDE..=MAX_SIDE).contains(side) && side.is_multiple_of(SIDE_MULTIPLE);
    size.split_once('x')
        .and_then(|(width, height)| Some((width.parse().ok()?, height.parse().ok()?)))
        .filter(|(width, height)| is_valid(width) && is_valid(height))
        .ok_or_else(|| {
            format!(
                "field 'size' must be 'auto' or '<width>x<height>' with sides from {MIN_SIDE} to {MAX_SIDE} that are multiples of {SIDE_MULTIPLE}"
            )
        })
}

/// Renders the images in the OpenAI response shape.
///
/// `seed` is not part of the OpenAI schema. It lets a client draw an image
/// again whose request named no seed.
pub(crate) fn render_response(response: &ImageResponse) -> String {
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs());
    json!({
        "created": created,
        "size": format!("{}x{}", response.width, response.height),
        "output_format": "png",
        "seed": response.seed,
        "data": response
            .images_base64
            .iter()
            .map(|image| json!({ "b64_json": image }))
            .collect::<Vec<_>>(),
    })
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn generate(body: Value) -> Result<ImageRequest, String> {
        ImageTask::Generate.parse(None, body.to_string().as_bytes())
    }

    fn edit(parts: &[(&str, &[u8])]) -> Result<ImageRequest, String> {
        let mut body = Vec::new();
        for (name, data) in parts {
            body.extend_from_slice(
                format!("--b\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n")
                    .as_bytes(),
            );
            body.extend_from_slice(data);
            body.extend_from_slice(b"\r\n");
        }
        body.extend_from_slice(b"--b--\r\n");
        ImageTask::Edit.parse(Some("multipart/form-data; boundary=b"), &body)
    }

    #[test]
    fn generation_defaults_leave_the_choice_to_the_model() {
        let request = generate(json!({"model": "m", "prompt": "a fox", "size": "auto"})).unwrap();
        assert_eq!((request.width, request.height), (None, None));
        assert_eq!(
            (request.steps, request.seed, request.count),
            (None, None, 1)
        );
        assert!(request.references_base64.is_empty());
        assert!(request.request_id.starts_with("image-"));
    }

    #[test]
    fn generation_reads_every_field() {
        let request = generate(json!({
            "model": "m", "prompt": "a fox", "size": "1024x768", "n": 2,
            "steps": 4, "seed": 0, "response_format": "b64_json"
        }))
        .unwrap();
        assert_eq!((request.width, request.height), (Some(1024), Some(768)));
        assert_eq!(
            (request.steps, request.seed, request.count),
            (Some(4), Some(0), 2)
        );
    }

    #[test]
    fn rejections_name_the_field_and_never_the_prompt() {
        let cases = [
            (json!({"prompt": "secret"}), "'model'"),
            (json!({"model": "m"}), "'prompt'"),
            (json!({"size": "1000x1024"}), "'size'"),
            (json!({"size": "128x1024"}), "'size'"),
            (json!({"size": "4096x1024"}), "'size'"),
            (json!({"size": "large"}), "'size'"),
            (json!({"n": 5}), "'n'"),
            (json!({"n": 0}), "'n'"),
            (json!({"steps": 51}), "'steps'"),
            (json!({"seed": -1}), "'seed'"),
            (json!({"response_format": "url"}), "response_format"),
            (json!({"output_format": "webp"}), "output_format"),
            (json!({"prompt": "secret".repeat(2_000)}), "'prompt'"),
        ];
        for (index, (fields, expected)) in cases.into_iter().enumerate() {
            let mut body = json!({"model": "m", "prompt": "secret"});
            if index < 2 {
                body = fields;
            } else {
                body.as_object_mut()
                    .unwrap()
                    .extend(fields.as_object().unwrap().clone());
            }
            let error = generate(body).unwrap_err();
            assert!(error.contains(expected), "{error}");
            assert!(!error.contains("secret"), "{error}");
        }
    }

    #[test]
    fn edit_reads_references_and_text_fields() {
        let request = edit(&[
            ("model", b"m"),
            ("prompt", b"make it night"),
            ("image[]", b"\x89PNG"),
            ("image[]", b"\xff\xd8"),
            ("seed", b"7"),
            ("size", b"512x512"),
        ])
        .unwrap();
        assert_eq!(
            request.references_base64,
            [base64_encode(b"\x89PNG"), base64_encode(b"\xff\xd8")]
        );
        assert_eq!((request.seed, request.width), (Some(7), Some(512)));
    }

    #[test]
    fn edit_rejects_missing_and_unsupported_parts() {
        let text: [(&str, &[u8]); 2] = [("model", b"m"), ("prompt", b"secret")];
        let with = |extra: &[(&'static str, &'static [u8])]| {
            edit(&[&text[..], extra].concat()).unwrap_err()
        };
        assert!(with(&[]).contains("'image' is required"));
        assert!(with(&[("image", b"")]).contains("empty"));
        assert!(with(&[("image", b"a"), ("mask", b"b")]).contains("'mask'"));
        assert!(with(&[("image", b"a".as_slice()); 5]).contains("maximum is 4"));
        assert!(with(&[("image", b"a"), ("n", b"two")]).contains("'n'"));
        assert!(ImageTask::Edit
            .parse(Some("application/json"), b"{}")
            .unwrap_err()
            .contains("multipart/form-data"));
    }

    #[test]
    fn response_lists_images_with_size_and_seed() {
        let rendered: Value = serde_json::from_str(&render_response(&ImageResponse {
            request_id: "image-1".to_string(),
            model: "m".to_string(),
            images_base64: vec!["AAAA".to_string(), "BBBB".to_string()],
            width: 1024,
            height: 768,
            seed: 7,
            text_encode_latency_ms: None,
            denoise_latency_ms: None,
            decode_latency_ms: None,
            image_encode_latency_ms: None,
        }))
        .unwrap();
        assert_eq!(rendered["data"][1]["b64_json"], "BBBB");
        assert_eq!(rendered["size"], "1024x768");
        assert_eq!(rendered["seed"], 7);
        assert!(rendered["created"].as_u64().unwrap() > 0);
    }
}
