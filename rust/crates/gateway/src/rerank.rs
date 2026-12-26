//! Cohere- and Jina-compatible `POST /v1/rerank`: request validation, ranking,
//! and response rendering.
//!
//! Error messages never repeat the query or a document, so they are safe to
//! log.

use crate::request_fields::{
    check_texts, optional_flag, optional_positive, optional_string, parse_object, required_string,
};
use mlx_runtime_protocol::{RerankRequest, RerankResponse};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicU64, Ordering};

static RERANK_REQUEST_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Most documents accepted in one request.
pub(crate) const MAX_DOCUMENTS: usize = 1_000;

/// Response fields the worker does not need to know about.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RankingOptions {
    /// Number of best results to return; all when absent.
    pub top_n: Option<u32>,
    /// Whether each result repeats its document.
    pub return_documents: bool,
}

/// Reports whether a request line targets the rerank endpoint.
pub(crate) fn is_rerank_route(request_line: &str) -> bool {
    request_line.starts_with("POST /v1/rerank ")
}

/// Validates the JSON body and builds the worker request.
pub(crate) fn parse_rerank_request(body: &[u8]) -> Result<(RerankRequest, RankingOptions), String> {
    let fields = parse_object(body)?;
    let model = required_string(&fields, "model")?.to_string();
    let query = required_string(&fields, "query")?.to_string();
    let documents = match fields.get("documents") {
        None | Some(Value::Null) => return Err("field 'documents' is required".to_string()),
        Some(Value::Array(items)) => items
            .iter()
            .map(document_text)
            .collect::<Option<Vec<_>>>()
            .ok_or("field 'documents' must hold strings or objects with a 'text' string")?,
        Some(_) => return Err("field 'documents' must be an array".to_string()),
    };
    check_texts("documents", &documents, MAX_DOCUMENTS)?;
    let options = RankingOptions {
        top_n: optional_positive(&fields, "top_n")?,
        return_documents: optional_flag(&fields, "return_documents")?,
    };
    let request = RerankRequest {
        request_id: format!(
            "rerank-{}",
            RERANK_REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed)
        ),
        model,
        query,
        documents,
        instruction: optional_string(&fields, "instruction")?.map(str::to_string),
    };
    Ok((request, options))
}

fn document_text(item: &Value) -> Option<String> {
    match item {
        Value::String(text) => Some(text.clone()),
        Value::Object(fields) => fields.get("text")?.as_str().map(str::to_string),
        _ => None,
    }
}

/// Renders the best results first, equal scores in request order. Returns
/// `None` when the worker did not send one finite score per document.
pub(crate) fn render_ranking(
    response: &RerankResponse,
    documents: &[String],
    options: RankingOptions,
) -> Option<String> {
    let scores = &response.scores;
    if scores.len() != documents.len() || scores.iter().any(|score| !score.is_finite()) {
        return None;
    }
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|left, right| scores[*right].total_cmp(&scores[*left]));
    order.truncate(options.top_n.map_or(usize::MAX, |count| count as usize));
    let results: Vec<Value> = order
        .into_iter()
        .map(|index| {
            let mut result = json!({"index": index, "relevance_score": scores[index]});
            if options.return_documents {
                result["document"] = json!({"text": documents[index]});
            }
            result
        })
        .collect();
    let body = json!({
        "id": response.request_id,
        "model": response.model,
        "results": results,
        "usage": {
            "prompt_tokens": response.prompt_tokens,
            "total_tokens": response.prompt_tokens,
        },
    });
    Some(body.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(body: Value) -> Result<(RerankRequest, RankingOptions), String> {
        parse_rerank_request(body.to_string().as_bytes())
    }

    fn response(scores: &[f64]) -> RerankResponse {
        RerankResponse {
            request_id: "rerank-1".to_string(),
            model: "ranker".to_string(),
            scores: scores.to_vec(),
            prompt_tokens: 40,
            tokenize_latency_ms: None,
            inference_latency_ms: None,
        }
    }

    fn ranking(scores: &[f64], options: RankingOptions) -> Option<Value> {
        let documents = ["a".to_string(), "b".to_string(), "c".to_string()];
        render_ranking(&response(scores), &documents, options)
            .map(|body| serde_json::from_str(&body).unwrap())
    }

    #[test]
    fn accepts_text_and_object_documents() {
        let (request, options) = parse(json!({
            "model": "r", "query": "q", "documents": ["a", {"text": "b"}],
            "top_n": 1, "return_documents": true, "instruction": "judge"
        }))
        .unwrap();
        assert_eq!(request.documents, ["a", "b"]);
        assert_eq!(request.instruction.as_deref(), Some("judge"));
        assert_eq!(
            options,
            RankingOptions {
                top_n: Some(1),
                return_documents: true
            }
        );
    }

    #[test]
    fn rejections_name_the_field_and_never_the_text() {
        let cases = [
            (
                json!({"query": "secret", "documents": ["secret"]}),
                "'model'",
            ),
            (json!({"model": "r", "documents": ["secret"]}), "'query'"),
            (json!({"model": "r", "query": "secret"}), "'documents'"),
            (
                json!({"model": "r", "query": "secret", "documents": "secret"}),
                "'documents'",
            ),
            (
                json!({"model": "r", "query": "secret", "documents": []}),
                "'documents'",
            ),
            (
                json!({"model": "r", "query": "secret", "documents": [{"body": "secret"}]}),
                "'text'",
            ),
            (
                json!({"model": "r", "query": "secret", "documents": ["secret", ""]}),
                "'documents[1]'",
            ),
            (
                json!({"model": "r", "query": "secret", "documents": ["secret"], "top_n": -1}),
                "'top_n'",
            ),
            (
                json!({"model": "r", "query": "secret", "documents": ["secret"], "return_documents": 1}),
                "'return_documents'",
            ),
        ];
        for (body, expected) in cases {
            let error = parse(body).unwrap_err();
            assert!(error.contains(expected), "{error}");
            assert!(!error.contains("secret"), "{error}");
        }
    }

    #[test]
    fn ranks_by_score_and_keeps_request_order_for_ties() {
        let all = RankingOptions {
            top_n: None,
            return_documents: false,
        };
        let body = ranking(&[0.2, 0.9, 0.2], all).unwrap();
        let order: Vec<_> = body["results"]
            .as_array()
            .unwrap()
            .iter()
            .map(|result| result["index"].as_u64().unwrap())
            .collect();
        assert_eq!(order, [1, 0, 2]);
        assert!(body["results"][0].get("document").is_none());
        assert_eq!(body["usage"]["total_tokens"], 40);

        let best = RankingOptions {
            top_n: Some(1),
            return_documents: true,
        };
        let body = ranking(&[0.2, 0.9, 0.2], best).unwrap();
        assert_eq!(
            body["results"],
            json!([{"index": 1, "relevance_score": 0.9, "document": {"text": "b"}}])
        );
    }

    #[test]
    fn malformed_worker_scores_are_not_rendered() {
        let all = RankingOptions {
            top_n: None,
            return_documents: false,
        };
        assert_eq!(ranking(&[0.5, 0.5], all), None);
        assert_eq!(ranking(&[0.5, 0.5, f64::NAN], all), None);
    }
}
