//! OpenAI-compatible `POST /v1/embeddings`: request validation and response
//! rendering.
//!
//! Error messages never repeat the input text, so they are safe to log.

use crate::request_fields::{
    check_texts, optional_positive, optional_string, parse_object, required_string,
};
use crate::speech::base64_decode;
use mlx_runtime_protocol::{EmbeddingRequest, EmbeddingResponse};
use serde::Serialize;
use serde_json::Value;
use std::sync::atomic::{AtomicU64, Ordering};

static EMBEDDING_REQUEST_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Most texts accepted in one request.
pub(crate) const MAX_INPUTS: usize = 2_048;

/// How vectors are written in the response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EncodingFormat {
    /// JSON arrays of numbers.
    Float,
    /// Little-endian 32-bit floats, standard base64 encoded.
    Base64,
}

#[derive(Serialize)]
#[serde(untagged)]
enum Vector<'a> {
    Float(Vec<f32>),
    Base64(&'a str),
}

#[derive(Serialize)]
struct Item<'a> {
    object: &'static str,
    index: usize,
    embedding: Vector<'a>,
}

#[derive(Serialize)]
struct Usage {
    prompt_tokens: u32,
    total_tokens: u32,
}

#[derive(Serialize)]
struct Body<'a> {
    object: &'static str,
    data: Vec<Item<'a>>,
    model: &'a str,
    usage: Usage,
}

/// Reports whether a request line targets the embeddings endpoint.
pub(crate) fn is_embeddings_route(request_line: &str) -> bool {
    request_line.starts_with("POST /v1/embeddings ")
}

/// Validates the JSON body and builds the worker request.
pub(crate) fn parse_embedding_request(
    body: &[u8],
) -> Result<(EmbeddingRequest, EncodingFormat), String> {
    let fields = parse_object(body)?;
    let model = required_string(&fields, "model")?.to_string();
    let inputs = match fields.get("input") {
        None | Some(Value::Null) => return Err("field 'input' is required".to_string()),
        Some(Value::String(text)) => vec![text.clone()],
        Some(Value::Array(items)) => items
            .iter()
            .map(|item| item.as_str().map(str::to_string))
            .collect::<Option<Vec<_>>>()
            .ok_or("field 'input' must be a string or an array of strings")?,
        Some(_) => return Err("field 'input' must be a string or an array of strings".to_string()),
    };
    check_texts("input", &inputs, MAX_INPUTS)?;
    let format = match optional_string(&fields, "encoding_format")? {
        None | Some("float") => EncodingFormat::Float,
        Some("base64") => EncodingFormat::Base64,
        Some(_) => return Err("unsupported encoding_format: must be float or base64".to_string()),
    };
    let request = EmbeddingRequest {
        request_id: format!(
            "embedding-{}",
            EMBEDDING_REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed)
        ),
        model,
        inputs,
        dimensions: optional_positive(&fields, "dimensions")?,
    };
    Ok((request, format))
}

/// Renders the response body, or `None` when the worker's vectors are not
/// `expected` well-formed ones.
pub(crate) fn render_embeddings(
    response: &EmbeddingResponse,
    format: EncodingFormat,
    expected: usize,
) -> Option<String> {
    if response.embeddings.len() != expected {
        return None;
    }
    let data = response
        .embeddings
        .iter()
        .enumerate()
        .map(|(index, encoded)| {
            Some(Item {
                object: "embedding",
                index,
                embedding: match format {
                    EncodingFormat::Base64 => Vector::Base64(encoded),
                    EncodingFormat::Float => Vector::Float(decode_vector(encoded)?),
                },
            })
        })
        .collect::<Option<Vec<_>>>()?;
    serde_json::to_string(&Body {
        object: "list",
        data,
        model: &response.model,
        usage: Usage {
            prompt_tokens: response.prompt_tokens,
            total_tokens: response.prompt_tokens,
        },
    })
    .ok()
}

fn decode_vector(encoded: &str) -> Option<Vec<f32>> {
    let bytes = base64_decode(encoded)?;
    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        return None;
    }
    let vector: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
        .collect();
    vector
        .iter()
        .all(|value| value.is_finite())
        .then_some(vector)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::base64_encode;
    use serde_json::json;

    fn parse(body: Value) -> Result<(EmbeddingRequest, EncodingFormat), String> {
        parse_embedding_request(body.to_string().as_bytes())
    }

    fn encoded(vector: &[f32]) -> String {
        let bytes: Vec<u8> = vector
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        base64_encode(&bytes)
    }

    fn response(embeddings: Vec<String>) -> EmbeddingResponse {
        EmbeddingResponse {
            request_id: "embedding-1".to_string(),
            model: "embedder".to_string(),
            embeddings,
            prompt_tokens: 7,
            tokenize_latency_ms: None,
            inference_latency_ms: None,
        }
    }

    #[test]
    fn accepts_one_text_or_many() {
        let (request, format) = parse(json!({"model": "e", "input": "one"})).unwrap();
        assert_eq!(request.inputs, ["one"]);
        assert_eq!(request.dimensions, None);
        assert_eq!(format, EncodingFormat::Float);

        let (request, format) = parse(json!({
            "model": "e", "input": ["one", "two"], "dimensions": 256,
            "encoding_format": "base64"
        }))
        .unwrap();
        assert_eq!(request.inputs, ["one", "two"]);
        assert_eq!(request.dimensions, Some(256));
        assert_eq!(format, EncodingFormat::Base64);
    }

    #[test]
    fn rejections_name_the_field_and_never_the_input() {
        let cases = [
            (json!({"input": "secret"}), "'model'"),
            (json!({"model": "e"}), "'input'"),
            (json!({"model": "e", "input": []}), "'input'"),
            (
                json!({"model": "e", "input": ["secret", " "]}),
                "'input[1]'",
            ),
            (
                json!({"model": "e", "input": ["secret", 3]}),
                "array of strings",
            ),
            (
                json!({"model": "e", "input": vec!["secret"; MAX_INPUTS + 1]}),
                "2049 entries",
            ),
            (
                json!({"model": "e", "input": "secret", "dimensions": 0}),
                "'dimensions'",
            ),
            (
                json!({"model": "e", "input": "secret", "encoding_format": "int8"}),
                "encoding_format",
            ),
        ];
        for (body, expected) in cases {
            let error = parse(body).unwrap_err();
            assert!(error.contains(expected), "{error}");
            assert!(!error.contains("secret"), "{error}");
        }
    }

    #[test]
    fn renders_floats_and_base64() {
        let vectors = response(vec![encoded(&[0.5, -1.0]), encoded(&[0.25, 0.0])]);
        let body: Value =
            serde_json::from_str(&render_embeddings(&vectors, EncodingFormat::Float, 2).unwrap())
                .unwrap();
        assert_eq!(body["object"], "list");
        assert_eq!(body["data"][0]["embedding"], json!([0.5, -1.0]));
        assert_eq!(body["data"][1]["index"], 1);
        assert_eq!(
            body["usage"],
            json!({"prompt_tokens": 7, "total_tokens": 7})
        );

        let body: Value =
            serde_json::from_str(&render_embeddings(&vectors, EncodingFormat::Base64, 2).unwrap())
                .unwrap();
        assert_eq!(body["data"][0]["embedding"], encoded(&[0.5, -1.0]));
    }

    #[test]
    fn malformed_worker_vectors_are_not_rendered() {
        for embeddings in [
            vec![],
            vec!["AAA=".to_string()],
            vec![encoded(&[f32::NAN])],
            vec![encoded(&[1.0]), encoded(&[1.0])],
        ] {
            assert_eq!(
                render_embeddings(&response(embeddings), EncodingFormat::Float, 1),
                None
            );
        }
    }
}
