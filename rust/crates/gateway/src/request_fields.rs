//! Typed access to the fields of a JSON request body.
//!
//! Error messages name the field and never repeat its value, so they are safe
//! to log.

use serde_json::{Map, Value};

/// Parses a request body that must be a JSON object.
pub(crate) fn parse_object(body: &[u8]) -> Result<Map<String, Value>, String> {
    let payload: Value = serde_json::from_slice(body).map_err(|err| {
        format!(
            "request body is not valid JSON (line {}, column {})",
            err.line(),
            err.column()
        )
    })?;
    match payload {
        Value::Object(fields) => Ok(fields),
        _ => Err("request body must be a JSON object".to_string()),
    }
}

/// Returns a string field; a missing, null, or blank one is `None`.
pub(crate) fn optional_string<'a>(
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

/// Returns a string field that must be present and not blank.
pub(crate) fn required_string<'a>(
    fields: &'a Map<String, Value>,
    name: &str,
) -> Result<&'a str, String> {
    optional_string(fields, name)?
        .ok_or_else(|| format!("field '{name}' is required and must not be empty"))
}

/// Returns a positive integer field; a missing or null one is `None`.
pub(crate) fn optional_positive(
    fields: &Map<String, Value>,
    name: &str,
) -> Result<Option<u32>, String> {
    match fields.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_u64()
            .and_then(|number| u32::try_from(number).ok())
            .filter(|number| *number > 0)
            .map(Some)
            .ok_or_else(|| format!("field '{name}' must be a positive integer")),
    }
}

/// Returns a boolean field; a missing or null one is `false`.
pub(crate) fn optional_flag(fields: &Map<String, Value>, name: &str) -> Result<bool, String> {
    match fields.get(name) {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(value)) => Ok(*value),
        Some(_) => Err(format!("field '{name}' must be a boolean")),
    }
}

/// Rejects an empty or oversized list of texts, and a blank text in it.
pub(crate) fn check_texts(name: &str, texts: &[String], maximum: usize) -> Result<(), String> {
    if texts.is_empty() {
        return Err(format!("field '{name}' must not be empty"));
    }
    if texts.len() > maximum {
        return Err(format!(
            "field '{name}' has {} entries; the maximum is {maximum}",
            texts.len()
        ));
    }
    match texts.iter().position(|text| text.trim().is_empty()) {
        Some(index) => Err(format!("field '{name}[{index}]' must not be empty")),
        None => Ok(()),
    }
}
