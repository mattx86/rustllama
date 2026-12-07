//! Integration tests for the OpenAI Responses adapter (`/v1/responses`).
//!
//! `MockEngine` drives the shape checks: the response object, the typed SSE event
//! sequence, `previous_response_id` chaining through the store, GET / DELETE /
//! input_items, and the 4xx paths.

use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::http::{header, Request, StatusCode};
use axum::Router;
use rustllama_engine::MockEngine;
use rustllama_server::{router, AppState, ServingModel};
use serde_json::{json, Value};
use tower::ServiceExt;

fn build_app() -> Router {
    let serving = ServingModel {
        engine: Arc::new(MockEngine),
        cpu_engine: None,
        model_id: "rustllama-mock".into(),
        gate: ServingModel::new_gate(),
        scheduler: ServingModel::new_scheduler(),
        pending: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        max_pending: rustllama_server::DEFAULT_MAX_PENDING_PER_MODEL,
        last_used: Arc::new(std::sync::atomic::AtomicU64::new(0)),
        multi: None,
    };
    router(AppState::new(serving, "0.0.0-test".into()))
}

async fn call(app: &Router, method: &str, uri: &str, body: Option<Value>) -> (StatusCode, String) {
    let mut req = Request::builder().method(method).uri(uri);
    let body = match body {
        Some(b) => {
            req = req.header(header::CONTENT_TYPE, "application/json");
            Body::from(b.to_string())
        }
        None => Body::empty(),
    };
    let resp = app.clone().oneshot(req.body(body).unwrap()).await.unwrap();
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), 1 << 22).await.unwrap();
    (status, String::from_utf8_lossy(&bytes).to_string())
}

async fn call_json(
    app: &Router,
    method: &str,
    uri: &str,
    body: Option<Value>,
) -> (StatusCode, Value) {
    let (status, text) = call(app, method, uri, body).await;
    let v = serde_json::from_str(&text).unwrap_or(Value::String(text));
    (status, v)
}

fn output_text(resp: &Value) -> String {
    resp["output"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|i| i["type"] == "message")
        .flat_map(|i| i["content"].as_array().unwrap().iter())
        .filter_map(|p| p["text"].as_str())
        .collect()
}

#[tokio::test]
async fn blocking_response_has_the_responses_shape() {
    let app = build_app();
    let (status, body) = call_json(
        &app,
        "POST",
        "/v1/responses",
        Some(json!({"model": "rustllama-mock", "input": "hello", "max_output_tokens": 16})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["object"], "response");
    assert!(body["id"].as_str().unwrap().starts_with("resp_"));
    assert!(matches!(
        body["status"].as_str(),
        Some("completed") | Some("incomplete")
    ));
    assert_eq!(body["model"], "rustllama-mock");
    let msg = body["output"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["type"] == "message")
        .expect("a message item");
    assert_eq!(msg["role"], "assistant");
    assert_eq!(msg["content"][0]["type"], "output_text");
    assert!(!output_text(&body).is_empty());
    let u = &body["usage"];
    assert!(u["input_tokens"].as_u64().is_some());
    assert!(u["output_tokens"].as_u64().unwrap() > 0);
    assert_eq!(
        u["total_tokens"].as_u64().unwrap(),
        u["input_tokens"].as_u64().unwrap() + u["output_tokens"].as_u64().unwrap()
    );
}

#[tokio::test]
async fn streaming_emits_the_typed_event_sequence() {
    let app = build_app();
    let (status, text) = call(
        &app,
        "POST",
        "/v1/responses",
        Some(json!({"model": "rustllama-mock", "input": "hello", "stream": true})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{text}");
    let mut events: Vec<(String, Value)> = Vec::new();
    for block in text.split("\n\n") {
        let mut name = None;
        let mut data = None;
        for line in block.lines() {
            if let Some(n) = line.strip_prefix("event:") {
                name = Some(n.trim().to_string());
            } else if let Some(d) = line.strip_prefix("data:") {
                data = Some(serde_json::from_str::<Value>(d.trim()).unwrap());
            }
        }
        if let (Some(n), Some(d)) = (name, data) {
            assert_eq!(d["type"], n.as_str(), "event name matches its type");
            events.push((n, d));
        }
    }
    let kinds: Vec<&str> = events.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(kinds.first(), Some(&"response.created"));
    assert_eq!(kinds.get(1), Some(&"response.in_progress"));
    let last = *kinds.last().unwrap();
    assert!(
        matches!(last, "response.completed" | "response.incomplete"),
        "{kinds:?}"
    );
    assert!(kinds.contains(&"response.output_item.added"));
    assert!(kinds.contains(&"response.output_text.delta"));
    assert!(kinds.contains(&"response.output_text.done"));
    assert!(
        !text.contains("[DONE]"),
        "the Responses stream has no [DONE]"
    );
    for (i, (_, d)) in events.iter().enumerate() {
        assert_eq!(d["sequence_number"], i as u64);
    }
    // The deltas add up to the final text.
    let deltas: String = events
        .iter()
        .filter(|(n, _)| n == "response.output_text.delta")
        .map(|(_, d)| d["delta"].as_str().unwrap().to_string())
        .collect();
    let done = events
        .iter()
        .find(|(n, _)| n == "response.output_text.done")
        .unwrap();
    assert_eq!(done.1["text"].as_str().unwrap(), deltas);
    let fin = &events.last().unwrap().1["response"];
    assert_eq!(output_text(fin), deltas);
}

#[tokio::test]
async fn store_get_input_items_previous_and_delete() {
    let app = build_app();
    let (status, first) = call_json(
        &app,
        "POST",
        "/v1/responses",
        Some(json!({
            "input": [{"role": "user", "content": [{"type": "input_text", "text": "one"}]}],
            "instructions": "be brief",
            "metadata": {"k": "v"}
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{first}");
    let id = first["id"].as_str().unwrap().to_string();
    assert_eq!(first["metadata"]["k"], "v");
    assert_eq!(first["instructions"], "be brief");

    let (status, got) = call_json(&app, "GET", &format!("/v1/responses/{id}"), None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(got["id"], id.as_str());
    assert_eq!(got["output"], first["output"]);

    let (status, items) = call_json(
        &app,
        "GET",
        &format!("/v1/responses/{id}/input_items"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(items["object"], "list");
    assert_eq!(items["data"][0]["type"], "message");
    assert_eq!(items["data"][0]["content"][0]["text"], "one");

    let (status, second) = call_json(
        &app,
        "POST",
        "/v1/responses",
        Some(json!({"input": "two", "previous_response_id": id})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{second}");
    assert_eq!(second["previous_response_id"], id.as_str());

    let (status, _) = call_json(&app, "DELETE", &format!("/v1/responses/{id}"), None).await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = call_json(&app, "GET", &format!("/v1/responses/{id}"), None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    // The second response's chain now has a gap: continuing it is a 404, not a
    // silently shortened conversation.
    let second_id = second["id"].as_str().unwrap();
    let (status, err) = call_json(
        &app,
        "POST",
        "/v1/responses",
        Some(json!({"input": "three", "previous_response_id": second_id})),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{err}");
    assert_eq!(err["error"]["param"], "previous_response_id");
}

#[tokio::test]
async fn store_false_is_not_kept() {
    let app = build_app();
    let (status, body) = call_json(
        &app,
        "POST",
        "/v1/responses",
        Some(json!({"input": "x", "store": false})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["store"], false);
    let id = body["id"].as_str().unwrap();
    let (status, _) = call_json(&app, "GET", &format!("/v1/responses/{id}"), None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn bad_requests_are_400_or_404() {
    let app = build_app();
    for body in [
        json!({"input": "x", "background": true}),
        json!({"input": "x", "conversation": "conv_1"}),
        json!({"input": [{"type": "item_reference", "id": "msg_1"}]}),
        json!({}),
    ] {
        let (status, err) = call_json(&app, "POST", "/v1/responses", Some(body.clone())).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body} -> {err}");
        assert!(err["error"]["message"].is_string());
    }
    let (status, _) = call_json(
        &app,
        "POST",
        "/v1/responses",
        Some(json!({"input": "x", "previous_response_id": "resp_missing"})),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, _) = call_json(
        &app,
        "POST",
        "/v1/responses",
        Some(json!({"model": "no-such-model", "input": "x"})),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}
