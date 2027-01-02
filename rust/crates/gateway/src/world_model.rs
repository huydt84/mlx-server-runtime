//! World-model endpoints `POST /v1/world/encode`, `POST /v1/world/predict`,
//! and `POST /v1/world/plan`: request validation and response rendering.
//!
//! Error messages name the field and never repeat frame payloads, so they are
//! safe to log.

use crate::embeddings::EncodingFormat;
use crate::request_fields::{
    optional_flag, optional_positive, optional_string, parse_object, required_string,
};
use crate::speech::base64_decode;
use mlx_runtime_protocol::{
    WorldEncodeRequest, WorldEncodeResponse, WorldPlanRequest, WorldPlanResponse, WorldPooling,
    WorldPredictRequest, WorldPredictResponse,
};
use serde_json::{json, Map, Value};
use std::sync::atomic::{AtomicU64, Ordering};

static WORLD_REQUEST_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Largest accepted body of a world-model request, including encoded frames.
pub(crate) const MAX_WORLD_BODY_BYTES: usize = 64 * 1024 * 1024;

const MAX_FRAMES: usize = 64;
const MAX_ACTIONS: usize = 16;
const ACTION_DIM: usize = 7;
const MAX_HORIZON: u32 = 8;
const MAX_SAMPLES: u32 = 512;
const MIN_SAMPLES: u32 = 4;
const MAX_CEM_STEPS: u32 = 25;
const DEFAULT_HORIZON: u32 = 1;
const DEFAULT_SAMPLES: u32 = 64;
const DEFAULT_TOPK: u32 = 10;
const DEFAULT_CEM_STEPS: u32 = 5;
const DEFAULT_MAX_NORM: f32 = 0.05;

/// World-model operation selected by the request path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WorldTask {
    Encode,
    Predict,
    Plan,
}

impl WorldTask {
    /// Maps an HTTP request line to the world-model task it targets, if any.
    pub(crate) fn from_request_line(request_line: &str) -> Option<Self> {
        if request_line.starts_with("POST /v1/world/encode ") {
            Some(Self::Encode)
        } else if request_line.starts_with("POST /v1/world/predict ") {
            Some(Self::Predict)
        } else if request_line.starts_with("POST /v1/world/plan ") {
            Some(Self::Plan)
        } else {
            None
        }
    }
}

/// Validates a `POST /v1/world/encode` request body.
pub(crate) fn parse_encode_request(
    body: &[u8],
) -> Result<(WorldEncodeRequest, EncodingFormat), String> {
    let fields = parse_object(body)?;
    let model = required_string(&fields, "model")?.to_string();
    let frames_base64 = parse_frames(&fields, "frames", true)?;
    let pooling = parse_pooling(&fields)?;
    let format = parse_encoding_format(&fields)?;
    let hierarchical = optional_flag(&fields, "hierarchical")?;
    let normalize = optional_flag(&fields, "normalize")?;
    let request = WorldEncodeRequest {
        request_id: next_request_id("world-encode"),
        model,
        frames_base64,
        pooling,
        hierarchical,
        normalize,
    };
    Ok((request, format))
}

/// Validates a `POST /v1/world/predict` request body.
pub(crate) fn parse_predict_request(
    body: &[u8],
) -> Result<(WorldPredictRequest, EncodingFormat), String> {
    let fields = parse_object(body)?;
    let model = required_string(&fields, "model")?.to_string();
    let frames_base64 = parse_frames(&fields, "frames", true)?;
    let goal_frames_base64 = parse_frames(&fields, "goal_frames", false)?;
    let states = parse_vectors(&fields, "states", MAX_FRAMES)?;
    let actions = parse_vectors(&fields, "actions", MAX_ACTIONS)?;
    let context_indices = parse_indices(&fields, "context_indices")?;
    let target_indices = parse_indices(&fields, "target_indices")?;
    let mask_index = parse_non_negative(&fields, "mask_index")?.unwrap_or(0);
    let pooling = parse_pooling(&fields)?;
    let format = parse_encoding_format(&fields)?;
    let normalize = optional_bool_default(&fields, "normalize", true)?;

    let has_ac = !actions.is_empty() || !states.is_empty();
    let has_masked = !context_indices.is_empty() || !target_indices.is_empty();
    if !has_ac && !has_masked {
        return Err(
            "provide either 'actions' and 'states' for rollout or 'context_indices' and 'target_indices' for masked prediction".to_string(),
        );
    }
    if has_ac && has_masked {
        return Err(
            "cannot combine action rollout fields with masked prediction indices in one request"
                .to_string(),
        );
    }
    if has_ac {
        if actions.is_empty() {
            return Err("field 'actions' is required when 'states' is provided".to_string());
        }
        if states.is_empty() {
            return Err("field 'states' is required when 'actions' is provided".to_string());
        }
        for (index, state) in states.iter().enumerate() {
            if state.len() != ACTION_DIM {
                return Err(format!(
                    "field 'states[{index}]' must have {ACTION_DIM} elements"
                ));
            }
        }
        for (index, action) in actions.iter().enumerate() {
            if action.len() != ACTION_DIM {
                return Err(format!(
                    "field 'actions[{index}]' must have {ACTION_DIM} elements"
                ));
            }
        }
    }
    if has_masked && (context_indices.is_empty() || target_indices.is_empty()) {
        return Err(
            "both 'context_indices' and 'target_indices' must be non-empty for masked prediction"
                .to_string(),
        );
    }

    let request = WorldPredictRequest {
        request_id: next_request_id("world-predict"),
        model,
        frames_base64,
        goal_frames_base64,
        states,
        actions,
        context_indices,
        target_indices,
        mask_index,
        pooling,
        normalize,
    };
    Ok((request, format))
}

/// Validates a `POST /v1/world/plan` request body.
pub(crate) fn parse_plan_request(body: &[u8]) -> Result<WorldPlanRequest, String> {
    let fields = parse_object(body)?;
    let model = required_string(&fields, "model")?.to_string();
    let frames_base64 = parse_frames(&fields, "frames", true)?;
    let goal_frames_base64 = parse_frames(&fields, "goal_frames", true)?;
    let state = parse_vector(&fields, "state")?;
    if state.len() != ACTION_DIM {
        return Err(format!("field 'state' must have {ACTION_DIM} elements"));
    }
    let horizon = bounded_positive(&fields, "horizon", 1, MAX_HORIZON)?.unwrap_or(DEFAULT_HORIZON);
    let samples =
        bounded_positive(&fields, "samples", MIN_SAMPLES, MAX_SAMPLES)?.unwrap_or(DEFAULT_SAMPLES);
    let topk = optional_positive(&fields, "topk")?.unwrap_or(DEFAULT_TOPK.min(samples));
    if topk > samples {
        return Err("field 'topk' must be at most 'samples'".to_string());
    }
    let cem_steps =
        bounded_positive(&fields, "cem_steps", 1, MAX_CEM_STEPS)?.unwrap_or(DEFAULT_CEM_STEPS);
    let max_norm = parse_positive_f32(&fields, "max_norm")?.unwrap_or(DEFAULT_MAX_NORM);
    if max_norm > 1.0 {
        return Err("field 'max_norm' must be at most 1.0".to_string());
    }
    let seed = parse_non_negative(&fields, "seed")?;
    Ok(WorldPlanRequest {
        request_id: next_request_id("world-plan"),
        model,
        frames_base64,
        goal_frames_base64,
        state,
        horizon,
        samples,
        topk,
        cem_steps,
        max_norm,
        seed,
    })
}

/// Renders a `WorldEncodeResponse` into HTTP JSON, or `None` if malformed.
pub(crate) fn render_encode_response(
    response: &WorldEncodeResponse,
    format: EncodingFormat,
) -> Option<String> {
    if format == EncodingFormat::Base64 {
        if !validate_base64_f32(&response.latent_base64, &response.shape) {
            return None;
        }
        return Some(render_base64_envelope(
            "world.encoding",
            &response.model,
            &response.architecture,
            Some((&response.mode, &response.grid)),
            &response.shape,
            "latent",
            &response.latent_base64,
            None,
            None,
            &json!({
                "frames": response.frames,
                "tokens": response.tokens,
                "preprocess_latency_ms": response.preprocess_latency_ms,
                "encode_latency_ms": response.encode_latency_ms,
            }),
        ));
    }
    let latent = render_tensor(&response.latent_base64, &response.shape, format)?;
    Some(
        json!({
            "object": "world.encoding",
            "model": response.model,
            "architecture": response.architecture,
            "mode": response.mode,
            "grid": response.grid,
            "shape": response.shape,
            "encoding_format": format_name(format),
            "latent": latent,
            "usage": {
                "frames": response.frames,
                "tokens": response.tokens,
                "preprocess_latency_ms": response.preprocess_latency_ms,
                "encode_latency_ms": response.encode_latency_ms,
            }
        })
        .to_string(),
    )
}

/// Renders a `WorldPredictResponse` into HTTP JSON, or `None` if malformed.
pub(crate) fn render_predict_response(
    response: &WorldPredictResponse,
    format: EncodingFormat,
) -> Option<String> {
    if response.energy.is_some_and(|value| !value.is_finite()) {
        return None;
    }
    if format == EncodingFormat::Base64 {
        if !validate_base64_f32(&response.predicted_latent_base64, &response.shape) {
            return None;
        }
        let states = (!response.predicted_states.is_empty()).then_some(&response.predicted_states);
        return Some(render_base64_envelope(
            "world.prediction",
            &response.model,
            &response.architecture,
            None,
            &response.shape,
            "predicted_latent",
            &response.predicted_latent_base64,
            states,
            response.energy,
            &json!({
                "frames": response.frames,
                "steps": response.steps,
                "encode_latency_ms": response.encode_latency_ms,
                "predict_latency_ms": response.predict_latency_ms,
            }),
        ));
    }
    let predicted = render_tensor(&response.predicted_latent_base64, &response.shape, format)?;
    let mut body = json!({
        "object": "world.prediction",
        "model": response.model,
        "architecture": response.architecture,
        "shape": response.shape,
        "encoding_format": format_name(format),
        "predicted_latent": predicted,
        "usage": {
            "frames": response.frames,
            "steps": response.steps,
            "encode_latency_ms": response.encode_latency_ms,
            "predict_latency_ms": response.predict_latency_ms,
        }
    });
    if !response.predicted_states.is_empty() {
        body["predicted_states"] = json!(response.predicted_states);
    }
    if let Some(energy) = response.energy {
        body["energy"] = json!(energy);
    }
    Some(body.to_string())
}

/// Renders a `WorldPlanResponse` into HTTP JSON, or `None` if malformed.
pub(crate) fn render_plan_response(response: &WorldPlanResponse) -> Option<String> {
    if !response.energy.is_finite() || response.actions.is_empty() {
        return None;
    }
    if response
        .actions
        .iter()
        .chain(response.predicted_states.iter())
        .flatten()
        .any(|value| !value.is_finite())
    {
        return None;
    }
    Some(
        json!({
            "object": "world.plan",
            "model": response.model,
            "architecture": response.architecture,
            "actions": response.actions,
            "predicted_states": response.predicted_states,
            "energy": response.energy,
            "usage": {
                "horizon": response.actions.len(),
                "encode_latency_ms": response.encode_latency_ms,
                "plan_latency_ms": response.plan_latency_ms,
            }
        })
        .to_string(),
    )
}

fn next_request_id(prefix: &str) -> String {
    format!(
        "{prefix}-{}",
        WORLD_REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed)
    )
}

fn format_name(format: EncodingFormat) -> &'static str {
    match format {
        EncodingFormat::Float => "float",
        EncodingFormat::Base64 => "base64",
    }
}

fn parse_encoding_format(fields: &Map<String, Value>) -> Result<EncodingFormat, String> {
    match optional_string(fields, "encoding_format")? {
        None | Some("float") => Ok(EncodingFormat::Float),
        Some("base64") => Ok(EncodingFormat::Base64),
        Some(_) => Err("unsupported encoding_format: must be float or base64".to_string()),
    }
}

fn parse_pooling(fields: &Map<String, Value>) -> Result<WorldPooling, String> {
    match optional_string(fields, "pooling")? {
        None | Some("mean") => Ok(WorldPooling::Mean),
        Some("tokens") | Some("none") => Ok(WorldPooling::Tokens),
        Some(_) => Err("unsupported pooling: must be mean or tokens".to_string()),
    }
}

fn optional_bool_default(
    fields: &Map<String, Value>,
    name: &str,
    default: bool,
) -> Result<bool, String> {
    match fields.get(name) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(value)) => Ok(*value),
        Some(_) => Err(format!("field '{name}' must be a boolean")),
    }
}

fn parse_non_negative(fields: &Map<String, Value>, name: &str) -> Result<Option<u32>, String> {
    match fields.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_u64()
            .and_then(|number| u32::try_from(number).ok())
            .map(Some)
            .ok_or_else(|| format!("field '{name}' must be a non-negative integer")),
    }
}

fn bounded_positive(
    fields: &Map<String, Value>,
    name: &str,
    minimum: u32,
    maximum: u32,
) -> Result<Option<u32>, String> {
    match optional_positive(fields, name)? {
        Some(value) if value < minimum || value > maximum => Err(format!(
            "field '{name}' must be between {minimum} and {maximum}"
        )),
        value => Ok(value),
    }
}

fn parse_positive_f32(fields: &Map<String, Value>, name: &str) -> Result<Option<f32>, String> {
    match fields.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_f64()
            .filter(|number| number.is_finite() && *number > 0.0)
            .map(|number| Some(number as f32))
            .ok_or_else(|| format!("field '{name}' must be a positive number")),
    }
}

fn strip_data_uri(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("data:") {
        if let Some((_, payload)) = rest.split_once(";base64,") {
            return payload.trim();
        }
    }
    trimmed
}

fn parse_frames(
    fields: &Map<String, Value>,
    name: &str,
    required: bool,
) -> Result<Vec<String>, String> {
    let Some(value) = fields.get(name) else {
        return if required {
            Err(format!("field '{name}' is required and must not be empty"))
        } else {
            Ok(Vec::new())
        };
    };
    if value.is_null() {
        return if required {
            Err(format!("field '{name}' is required and must not be empty"))
        } else {
            Ok(Vec::new())
        };
    }
    let items = value
        .as_array()
        .ok_or_else(|| format!("field '{name}' must be an array of base64 image strings"))?;
    if items.is_empty() {
        return if required {
            Err(format!("field '{name}' must not be empty"))
        } else {
            Ok(Vec::new())
        };
    }
    if items.len() > MAX_FRAMES {
        return Err(format!(
            "field '{name}' has {} frames; the maximum is {MAX_FRAMES}",
            items.len()
        ));
    }
    let mut frames = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        let Some(raw) = item.as_str() else {
            return Err(format!("field '{name}[{index}]' must be a base64 string"));
        };
        let payload = strip_data_uri(raw);
        if payload.is_empty() {
            return Err(format!("field '{name}[{index}]' must not be empty"));
        }
        frames.push(payload.to_string());
    }
    Ok(frames)
}

fn parse_vector(fields: &Map<String, Value>, name: &str) -> Result<Vec<f32>, String> {
    let Some(value) = fields.get(name) else {
        return Err(format!("field '{name}' is required"));
    };
    parse_float_slice(value, name)
}

fn parse_vectors(
    fields: &Map<String, Value>,
    name: &str,
    maximum: usize,
) -> Result<Vec<Vec<f32>>, String> {
    let Some(value) = fields.get(name) else {
        return Ok(Vec::new());
    };
    if value.is_null() {
        return Ok(Vec::new());
    }
    let items = value
        .as_array()
        .ok_or_else(|| format!("field '{name}' must be an array of numeric vectors"))?;
    if items.len() > maximum {
        return Err(format!(
            "field '{name}' has {} entries; the maximum is {maximum}",
            items.len()
        ));
    }
    items
        .iter()
        .enumerate()
        .map(|(index, item)| parse_float_slice(item, &format!("{name}[{index}]")))
        .collect()
}

fn parse_float_slice(value: &Value, name: &str) -> Result<Vec<f32>, String> {
    let items = value
        .as_array()
        .ok_or_else(|| format!("field '{name}' must be an array of numbers"))?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let Some(number) = item.as_f64().filter(|v| v.is_finite()) else {
            return Err(format!("field '{name}' must contain only finite numbers"));
        };
        out.push(number as f32);
    }
    Ok(out)
}

fn parse_indices(fields: &Map<String, Value>, name: &str) -> Result<Vec<u32>, String> {
    let Some(value) = fields.get(name) else {
        return Ok(Vec::new());
    };
    if value.is_null() {
        return Ok(Vec::new());
    }
    let items = value
        .as_array()
        .ok_or_else(|| format!("field '{name}' must be an array of non-negative integers"))?;
    let mut indices = Vec::with_capacity(items.len());
    for item in items {
        let Some(index) = item.as_u64().and_then(|v| u32::try_from(v).ok()) else {
            return Err(format!(
                "field '{name}' must contain only non-negative integers"
            ));
        };
        indices.push(index);
    }
    Ok(indices)
}

fn validate_base64_f32(encoded: &str, shape: &[u32]) -> bool {
    let Some(expected) = shape
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim as usize))
    else {
        return false;
    };
    if expected == 0 || shape.is_empty() {
        return false;
    }
    let bytes = encoded.as_bytes();
    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        return false;
    }
    let padding = bytes
        .iter()
        .rev()
        .take(2)
        .take_while(|&&b| b == b'=')
        .count();
    let decoded_len = (bytes.len() / 4) * 3 - padding;
    if decoded_len != expected * 4 {
        return false;
    }
    let payload_end = bytes.len() - padding;
    bytes[..payload_end]
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || b == b'+' || b == b'/')
}

#[allow(clippy::too_many_arguments)]
fn render_base64_envelope(
    object: &str,
    model: &str,
    architecture: &str,
    mode_and_grid: Option<(&str, &[u32; 3])>,
    shape: &[u32],
    tensor_key: &str,
    tensor_b64: &str,
    predicted_states: Option<&Vec<Vec<f32>>>,
    energy: Option<f64>,
    usage: &Value,
) -> String {
    let mut out = String::with_capacity(tensor_b64.len() + 384);
    out.push_str("{\"object\":");
    out.push_str(&serde_json::to_string(object).unwrap_or_default());
    out.push_str(",\"model\":");
    out.push_str(&serde_json::to_string(model).unwrap_or_default());
    out.push_str(",\"architecture\":");
    out.push_str(&serde_json::to_string(architecture).unwrap_or_default());
    if let Some((mode, grid)) = mode_and_grid {
        out.push_str(",\"mode\":");
        out.push_str(&serde_json::to_string(mode).unwrap_or_default());
        out.push_str(",\"grid\":");
        out.push_str(&serde_json::to_string(grid).unwrap_or_default());
    }
    out.push_str(",\"shape\":");
    out.push_str(&serde_json::to_string(shape).unwrap_or_default());
    out.push_str(",\"encoding_format\":\"base64\",\"");
    out.push_str(tensor_key);
    out.push_str("\":\"");
    out.push_str(tensor_b64);
    out.push('"');
    if let Some(states) = predicted_states {
        out.push_str(",\"predicted_states\":");
        out.push_str(&serde_json::to_string(states).unwrap_or_default());
    }
    if let Some(value) = energy {
        out.push_str(",\"energy\":");
        out.push_str(&serde_json::to_string(&value).unwrap_or_default());
    }
    out.push_str(",\"usage\":");
    out.push_str(&usage.to_string());
    out.push('}');
    out
}

fn render_tensor(encoded: &str, shape: &[u32], format: EncodingFormat) -> Option<Value> {
    let expected: usize = shape
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim as usize))?;
    if expected == 0 || shape.is_empty() {
        return None;
    }
    let values = decode_f32_vector(encoded)?;
    if values.len() != expected {
        return None;
    }
    match format {
        EncodingFormat::Base64 => Some(Value::String(encoded.to_string())),
        EncodingFormat::Float => match shape {
            [_] => Some(json!(values)),
            [rows, cols] => {
                let cols = *cols as usize;
                let mut nested = Vec::with_capacity(*rows as usize);
                for chunk in values.chunks_exact(cols) {
                    nested.push(json!(chunk));
                }
                Some(Value::Array(nested))
            }
            _ => Some(json!(values)),
        },
    }
}

fn decode_f32_vector(encoded: &str) -> Option<Vec<f32>> {
    let bytes = base64_decode(encoded)?;
    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        return None;
    }
    let vector: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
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

    fn encode_floats(values: &[f32]) -> String {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        base64_encode(&bytes)
    }

    #[test]
    fn encodes_parse_strips_data_uri_and_uses_defaults() {
        let body = json!({
            "model": "vjepa",
            "frames": ["data:image/png;base64,iVBORw=="]
        });
        let (req, fmt) = parse_encode_request(body.to_string().as_bytes()).unwrap();
        assert_eq!(req.frames_base64, ["iVBORw=="]);
        assert_eq!(req.pooling, WorldPooling::Mean);
        assert!(!req.hierarchical);
        assert!(!req.normalize);
        assert_eq!(fmt, EncodingFormat::Float);
    }

    #[test]
    fn predict_accepts_ac_and_masked_modes_and_rejects_mixed() {
        let ac = json!({
            "model": "vjepa-ac",
            "frames": ["AAAA"],
            "states": [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5]],
            "actions": [[0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
            "pooling": "tokens",
            "encoding_format": "base64"
        });
        let (req, fmt) = parse_predict_request(ac.to_string().as_bytes()).unwrap();
        assert_eq!(req.actions.len(), 1);
        assert_eq!(req.pooling, WorldPooling::Tokens);
        assert_eq!(fmt, EncodingFormat::Base64);

        let masked = json!({
            "model": "vjepa21",
            "frames": ["AAAA", "BBBB"],
            "context_indices": [0, 1],
            "target_indices": [2, 3],
            "mask_index": 0
        });
        let (req, _) = parse_predict_request(masked.to_string().as_bytes()).unwrap();
        assert_eq!(req.context_indices, [0, 1]);
        assert_eq!(req.target_indices, [2, 3]);

        let mixed = json!({
            "model": "m",
            "frames": ["AAAA"],
            "states": [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
            "actions": [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
            "context_indices": [0],
            "target_indices": [1]
        });
        assert!(parse_predict_request(mixed.to_string().as_bytes())
            .unwrap_err()
            .contains("cannot combine"));
    }

    #[test]
    fn plan_validation_enforces_bounds_and_never_quotes_frames() {
        let valid = json!({
            "model": "vjepa-ac",
            "frames": ["c2VjcmV0"],
            "goal_frames": ["Z29hbA=="],
            "state": [0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 0.0],
            "horizon": 2,
            "samples": 16,
            "topk": 4,
            "cem_steps": 3,
            "max_norm": 0.05,
            "seed": 42
        });
        let req = parse_plan_request(valid.to_string().as_bytes()).unwrap();
        assert_eq!(
            (req.horizon, req.samples, req.topk, req.cem_steps),
            (2, 16, 4, 3)
        );
        assert_eq!(req.seed, Some(42));

        let bad_topk = json!({
            "model": "vjepa-ac",
            "frames": ["c2VjcmV0"],
            "goal_frames": ["Z29hbA=="],
            "state": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "samples": 8,
            "topk": 12
        });
        let err = parse_plan_request(bad_topk.to_string().as_bytes()).unwrap_err();
        assert!(err.contains("topk"));
        assert!(!err.contains("c2VjcmV0"));
    }

    #[test]
    fn renders_1d_and_2d_float_and_base64_latents() {
        let resp = WorldEncodeResponse {
            request_id: "world-encode-1".to_string(),
            model: "vjepa".to_string(),
            architecture: "vjepa2.1".to_string(),
            mode: "video".to_string(),
            grid: [1, 2, 1],
            shape: vec![2, 2],
            latent_base64: encode_floats(&[0.5, -1.0, 0.25, 2.0]),
            frames: 2,
            tokens: 2,
            preprocess_latency_ms: Some(4),
            encode_latency_ms: Some(12),
        };
        let rendered: Value =
            serde_json::from_str(&render_encode_response(&resp, EncodingFormat::Float).unwrap())
                .unwrap();
        assert_eq!(rendered["object"], "world.encoding");
        assert_eq!(rendered["latent"], json!([[0.5, -1.0], [0.25, 2.0]]));

        let b64: Value =
            serde_json::from_str(&render_encode_response(&resp, EncodingFormat::Base64).unwrap())
                .unwrap();
        assert_eq!(b64["encoding_format"], "base64");
        assert_eq!(b64["latent"], resp.latent_base64);

        let mut malformed = resp.clone();
        malformed.latent_base64 = "AAAA".to_string();
        assert_eq!(
            render_encode_response(&malformed, EncodingFormat::Base64),
            None
        );
        malformed.latent_base64 = "bad!chars=======".to_string();
        assert_eq!(
            render_encode_response(&malformed, EncodingFormat::Base64),
            None
        );
    }
}
