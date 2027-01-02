use crate::config::RuntimeConfig;
use crate::errors::GatewayError;
use crate::images::ImageTask;
use crate::openai::{ChatCompletionHttpRequest, ChatCompletionHttpResponse};
use crate::supervisor::RuntimeState;
use crate::telemetry::RequestTracker;
use crate::world_model::{WorldTask, MAX_WORLD_BODY_BYTES};
use mlx_runtime_protocol::{
    AudioTask, BenchmarkResetState, ChatCompletionDelta, ChatCompletionRequest,
    ChatCompletionResponse, ChatMessage, ContentPart, EmbeddingRequest, EmbeddingResponse,
    ImageRequest, ImageResponse, MessageContent, MessageRole, ModelKind, ModelState, ModelStatus,
    RerankRequest, RerankResponse, SpeechRequest, SpeechResponse, TranscriptionRequest,
    TranscriptionResponse, WorldEncodeRequest, WorldEncodeResponse, WorldPlanRequest,
    WorldPlanResponse, WorldPredictRequest, WorldPredictResponse,
};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::fd::AsRawFd;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const REJECTED_UPLOAD_READ_TIMEOUT: Duration = Duration::from_secs(1);
const REJECTED_UPLOAD_TOTAL_TIMEOUT: Duration = Duration::from_secs(10);

/// Service used by the HTTP layer to fulfill completions.
pub trait ChatCompletionService: Send + Sync {
    /// Execute a non-streaming chat completion request.
    fn complete(
        &self,
        request: ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, GatewayError>;

    /// Stream a chat completion and return the final response.
    fn stream(
        &self,
        request: ChatCompletionRequest,
        on_delta: &mut dyn FnMut(ChatCompletionDelta) -> Result<(), GatewayError>,
    ) -> Result<ChatCompletionResponse, GatewayError> {
        let _ = on_delta;
        self.complete(request)
    }

    /// Cancel an in-flight completion, if supported.
    fn cancel(&self, _request_id: &str) -> Result<(), GatewayError> {
        Ok(())
    }

    /// Transcribe or translate one audio upload.
    fn transcribe(
        &self,
        _request: TranscriptionRequest,
    ) -> Result<TranscriptionResponse, GatewayError> {
        Err(GatewayError::Protocol(
            "audio transcription is unavailable".to_string(),
        ))
    }

    /// Synthesize one clip from text.
    fn synthesize(&self, _request: SpeechRequest) -> Result<SpeechResponse, GatewayError> {
        Err(GatewayError::Protocol(
            "speech synthesis is unavailable".to_string(),
        ))
    }

    /// Generate or edit the images of one request.
    fn generate_images(&self, _request: ImageRequest) -> Result<ImageResponse, GatewayError> {
        Err(GatewayError::Protocol(
            "image generation is unavailable".to_string(),
        ))
    }

    /// Embed the texts of one request.
    fn embed(&self, _request: EmbeddingRequest) -> Result<EmbeddingResponse, GatewayError> {
        Err(GatewayError::Protocol(
            "embedding is unavailable".to_string(),
        ))
    }

    /// Score documents against one query.
    fn rerank(&self, _request: RerankRequest) -> Result<RerankResponse, GatewayError> {
        Err(GatewayError::Protocol(
            "reranking is unavailable".to_string(),
        ))
    }

    /// Encode image or video frames into world-model latent features.
    fn world_encode(
        &self,
        _request: WorldEncodeRequest,
    ) -> Result<WorldEncodeResponse, GatewayError> {
        Err(GatewayError::Protocol(
            "world model encoding is unavailable".to_string(),
        ))
    }

    /// Predict future or masked latent states with a world model.
    fn world_predict(
        &self,
        _request: WorldPredictRequest,
    ) -> Result<WorldPredictResponse, GatewayError> {
        Err(GatewayError::Protocol(
            "world model prediction is unavailable".to_string(),
        ))
    }

    /// Plan an action trajectory with an action-conditioned world model.
    fn world_plan(&self, _request: WorldPlanRequest) -> Result<WorldPlanResponse, GatewayError> {
        Err(GatewayError::Protocol(
            "world model planning is unavailable".to_string(),
        ))
    }

    /// Reset idle worker state for an authorized benchmark process.
    fn benchmark_reset(
        &self,
        _clear_cache: bool,
        _reset_counters: bool,
    ) -> Result<BenchmarkResetState, GatewayError> {
        Err(GatewayError::Protocol(
            "benchmark reset is unavailable".to_string(),
        ))
    }
}

impl<T: ChatCompletionService + ?Sized> ChatCompletionService for Arc<T> {
    fn complete(
        &self,
        request: ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, GatewayError> {
        (**self).complete(request)
    }

    fn stream(
        &self,
        request: ChatCompletionRequest,
        on_delta: &mut dyn FnMut(ChatCompletionDelta) -> Result<(), GatewayError>,
    ) -> Result<ChatCompletionResponse, GatewayError> {
        (**self).stream(request, on_delta)
    }

    fn cancel(&self, request_id: &str) -> Result<(), GatewayError> {
        (**self).cancel(request_id)
    }

    fn transcribe(
        &self,
        request: TranscriptionRequest,
    ) -> Result<TranscriptionResponse, GatewayError> {
        (**self).transcribe(request)
    }

    fn synthesize(&self, request: SpeechRequest) -> Result<SpeechResponse, GatewayError> {
        (**self).synthesize(request)
    }

    fn generate_images(&self, request: ImageRequest) -> Result<ImageResponse, GatewayError> {
        (**self).generate_images(request)
    }

    fn embed(&self, request: EmbeddingRequest) -> Result<EmbeddingResponse, GatewayError> {
        (**self).embed(request)
    }

    fn rerank(&self, request: RerankRequest) -> Result<RerankResponse, GatewayError> {
        (**self).rerank(request)
    }

    fn world_encode(
        &self,
        request: WorldEncodeRequest,
    ) -> Result<WorldEncodeResponse, GatewayError> {
        (**self).world_encode(request)
    }

    fn world_predict(
        &self,
        request: WorldPredictRequest,
    ) -> Result<WorldPredictResponse, GatewayError> {
        (**self).world_predict(request)
    }

    fn world_plan(&self, request: WorldPlanRequest) -> Result<WorldPlanResponse, GatewayError> {
        (**self).world_plan(request)
    }

    fn benchmark_reset(
        &self,
        clear_cache: bool,
        reset_counters: bool,
    ) -> Result<BenchmarkResetState, GatewayError> {
        (**self).benchmark_reset(clear_cache, reset_counters)
    }
}

impl ChatCompletionService for crate::ipc::WorkerClient {
    fn complete(
        &self,
        request: ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, GatewayError> {
        self.complete_chat(request)
    }

    fn stream(
        &self,
        request: ChatCompletionRequest,
        on_delta: &mut dyn FnMut(ChatCompletionDelta) -> Result<(), GatewayError>,
    ) -> Result<ChatCompletionResponse, GatewayError> {
        self.stream_chat(request, on_delta)
    }

    fn cancel(&self, request_id: &str) -> Result<(), GatewayError> {
        self.cancel_chat(request_id)
    }

    fn transcribe(
        &self,
        request: TranscriptionRequest,
    ) -> Result<TranscriptionResponse, GatewayError> {
        crate::ipc::WorkerClient::transcribe(self, request)
    }

    fn synthesize(&self, request: SpeechRequest) -> Result<SpeechResponse, GatewayError> {
        crate::ipc::WorkerClient::synthesize(self, request)
    }

    fn generate_images(&self, request: ImageRequest) -> Result<ImageResponse, GatewayError> {
        crate::ipc::WorkerClient::generate_images(self, request)
    }

    fn embed(&self, request: EmbeddingRequest) -> Result<EmbeddingResponse, GatewayError> {
        crate::ipc::WorkerClient::embed(self, request)
    }

    fn rerank(&self, request: RerankRequest) -> Result<RerankResponse, GatewayError> {
        crate::ipc::WorkerClient::rerank(self, request)
    }

    fn world_encode(
        &self,
        request: WorldEncodeRequest,
    ) -> Result<WorldEncodeResponse, GatewayError> {
        crate::ipc::WorkerClient::world_encode(self, request)
    }

    fn world_predict(
        &self,
        request: WorldPredictRequest,
    ) -> Result<WorldPredictResponse, GatewayError> {
        crate::ipc::WorkerClient::world_predict(self, request)
    }

    fn world_plan(&self, request: WorldPlanRequest) -> Result<WorldPlanResponse, GatewayError> {
        crate::ipc::WorkerClient::world_plan(self, request)
    }

    fn benchmark_reset(
        &self,
        clear_cache: bool,
        reset_counters: bool,
    ) -> Result<BenchmarkResetState, GatewayError> {
        self.benchmark_reset(clear_cache, reset_counters)
    }
}

struct AppState {
    runtime: RuntimeState,
    generation: crate::config::GenerationConfig,
    limits: crate::config::RequestLimits,
    telemetry: crate::config::TelemetryConfig,
    admission: Arc<RequestAdmission>,
    model: String,
    vlm_model: Option<String>,
    transcription_model: Option<String>,
    test_backend: Option<Arc<dyn ChatCompletionService>>,
}

struct RequestAdmission {
    max_pending_requests: usize,
    max_active_requests: usize,
    request_timeout: Duration,
    state: Mutex<AdmissionState>,
    wakeup: Condvar,
}

struct AdmissionState {
    active: usize,
    waiting: usize,
}

struct RequestPermit {
    admission: Arc<RequestAdmission>,
}

impl Drop for RequestPermit {
    fn drop(&mut self) {
        if let Ok(mut state) = self.admission.state.lock() {
            if state.active > 0 {
                state.active -= 1;
            }
            self.admission.wakeup.notify_one();
        }
    }
}

impl RequestAdmission {
    fn new(
        max_pending_requests: usize,
        max_active_requests: usize,
        request_timeout: Duration,
    ) -> Self {
        Self {
            max_pending_requests,
            max_active_requests,
            request_timeout,
            state: Mutex::new(AdmissionState {
                active: 0,
                waiting: 0,
            }),
            wakeup: Condvar::new(),
        }
    }

    #[cfg(test)]
    fn acquire(self: &Arc<Self>) -> Result<RequestPermit, HttpResponse> {
        match self.acquire_until(None)? {
            Some(permit) => Ok(permit),
            None => Err(json_error_response(
                "500 Internal Server Error",
                "BACKPRESSURE_CANCELLED",
                "request admission cancelled unexpectedly",
            )),
        }
    }

    fn snapshot(&self) -> Result<(usize, usize), HttpResponse> {
        let guard = self.state.lock().map_err(|_| {
            json_error_response(
                "500 Internal Server Error",
                "BACKPRESSURE_LOCK_POISONED",
                "request admission lock poisoned",
            )
        })?;
        Ok((guard.active, guard.waiting))
    }

    fn acquire_until(
        self: &Arc<Self>,
        disconnected: Option<&AtomicBool>,
    ) -> Result<Option<RequestPermit>, HttpResponse> {
        let deadline = Instant::now() + self.request_timeout;
        let mut guard = self.state.lock().map_err(|_| {
            json_error_response(
                "500 Internal Server Error",
                "BACKPRESSURE_LOCK_POISONED",
                "request admission lock poisoned",
            )
        })?;

        loop {
            if disconnected.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
                return Ok(None);
            }
            if guard.active < self.max_active_requests {
                guard.active += 1;
                return Ok(Some(RequestPermit {
                    admission: self.clone(),
                }));
            }

            if guard.waiting >= self.max_pending_requests {
                return Err(json_error_response(
                    "429 Too Many Requests",
                    "QUEUE_FULL",
                    "request queue is full",
                ));
            }

            guard.waiting += 1;
            let now = Instant::now();
            let wait_for = deadline.saturating_duration_since(now);
            let wait_for = if disconnected.is_some() {
                wait_for.min(Duration::from_millis(50))
            } else {
                wait_for
            };
            let (next_guard, wait_result) =
                self.wakeup.wait_timeout(guard, wait_for).map_err(|_| {
                    json_error_response(
                        "500 Internal Server Error",
                        "BACKPRESSURE_LOCK_POISONED",
                        "request admission lock poisoned",
                    )
                })?;
            guard = next_guard;
            if guard.waiting > 0 {
                guard.waiting -= 1;
            }

            if wait_result.timed_out() && Instant::now() >= deadline {
                return Err(json_error_response(
                    "429 Too Many Requests",
                    "QUEUE_TIMEOUT",
                    "request queue wait timed out",
                ));
            }
        }
    }
}

/// Bound HTTP server with cooperative acceptance shutdown and bounded draining.
pub struct HttpServer {
    listener: TcpListener,
    config: RuntimeConfig,
    runtime: RuntimeState,
    admission: Arc<RequestAdmission>,
}

impl HttpServer {
    /// Binds the configured address without accepting traffic yet.
    pub fn bind(config: RuntimeConfig, runtime: RuntimeState) -> Result<Self, GatewayError> {
        let listener = TcpListener::bind(format!("{}:{}", config.server.host, config.server.port))?;
        listener.set_nonblocking(true)?;
        let admission = Arc::new(RequestAdmission::new(
            config.limits.max_pending_requests,
            config.limits.max_active_requests,
            Duration::from_secs(config.limits.request_timeout_seconds),
        ));
        Ok(Self {
            listener,
            config,
            runtime,
            admission,
        })
    }

    /// Accepts requests until shutdown, then gives active connections time to finish.
    pub fn serve_until(
        &self,
        shutdown: &AtomicBool,
        drain_timeout: Duration,
    ) -> Result<(), GatewayError> {
        let mut connections = Vec::new();
        while !shutdown.load(Ordering::Relaxed) {
            match self.listener.accept() {
                Ok((stream, _address)) => {
                    let state = AppState {
                        runtime: self.runtime.clone(),
                        generation: self.config.generation.clone(),
                        limits: self.config.limits.clone(),
                        telemetry: self.config.telemetry.clone(),
                        admission: self.admission.clone(),
                        model: self.config.worker.model.clone(),
                        vlm_model: self.config.worker.vlm_model.clone(),
                        transcription_model: self.config.worker.transcription_model.clone(),
                        test_backend: None,
                    };
                    connections.push(thread::spawn(move || {
                        let _ = handle_connection(stream, state);
                    }));
                    reap_finished_connections(&mut connections);
                }
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                    reap_finished_connections(&mut connections);
                    wait_for_connection(&self.listener, Duration::from_millis(20));
                }
                Err(err) => return Err(GatewayError::Io(err)),
            }
        }

        drain_connections(&mut connections, drain_timeout);
        Ok(())
    }

    #[cfg(test)]
    fn local_addr(&self) -> std::net::SocketAddr {
        self.listener.local_addr().unwrap()
    }
}

/// Blocks until a client connects, at most for `timeout`.
fn wait_for_connection(listener: &TcpListener, timeout: Duration) {
    let mut watched = libc::pollfd {
        fd: listener.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    // SAFETY: `watched` is one valid entry and `listener` keeps its descriptor open.
    let result = unsafe { libc::poll(&mut watched, 1, timeout.as_millis() as libc::c_int) };
    if result < 0 {
        thread::sleep(timeout);
    }
}

fn reap_finished_connections(connections: &mut Vec<thread::JoinHandle<()>>) {
    let mut pending = Vec::with_capacity(connections.len());
    for connection in connections.drain(..) {
        if connection.is_finished() {
            let _ = connection.join();
        } else {
            pending.push(connection);
        }
    }
    *connections = pending;
}

fn drain_connections(connections: &mut Vec<thread::JoinHandle<()>>, timeout: Duration) {
    let deadline = Instant::now() + timeout;
    while !connections.is_empty() && Instant::now() < deadline {
        reap_finished_connections(connections);
        if !connections.is_empty() {
            thread::sleep(Duration::from_millis(20));
        }
    }
    reap_finished_connections(connections);
}

fn handle_connection(mut stream: TcpStream, state: AppState) -> Result<(), GatewayError> {
    stream.set_nonblocking(false)?;
    stream.set_nodelay(true)?;
    let mut reader = BufReader::new(&stream);
    let mut request_line = String::new();
    let _ = reader.read_line(&mut request_line)?;

    let headers = read_headers(&mut reader)?;
    let content_length = headers
        .get("content-length")
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(0);
    let audio_task = crate::audio::audio_route(&request_line);
    let is_speech = crate::speech::is_speech_route(&request_line);
    let is_chat = request_line.starts_with("POST /v1/chat/completions ");
    let retrieval = RetrievalTask::from_request_line(&request_line);
    let image_task = ImageTask::from_request_line(&request_line);
    let world_task = WorldTask::from_request_line(&request_line);
    let max_text_body = if let Some(task) = image_task {
        Some(task.max_body_bytes())
    } else if world_task.is_some() {
        Some(MAX_WORLD_BODY_BYTES)
    } else if is_speech {
        Some(crate::speech::MAX_SPEECH_BODY_BYTES)
    } else if is_chat {
        Some(state.limits.max_chat_body_bytes)
    } else {
        retrieval.map(|_| MAX_RETRIEVAL_BODY_BYTES)
    };
    if let Some(response) =
        oversized_upload_response(audio_task, max_text_body, content_length, &state.limits)
    {
        write_response(
            &mut &stream,
            &response.status,
            response.content_type,
            &response.body,
        )?;
        discard_unread_upload(&stream, &mut reader, content_length);
        return Ok(());
    }
    let mut body = vec![0; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }

    let is_stream = request_line.starts_with("POST /v1/chat/completions ")
        && request_streams(&body).unwrap_or(false);
    if is_stream {
        stream_chat_completion(&mut stream, &body, &state)?;
        return Ok(());
    }

    if request_line.starts_with("POST /v1/chat/completions ") && !is_stream {
        let disconnect_monitor = DisconnectMonitor::start(stream.try_clone()?)?;
        let response =
            handle_chat_completion(&body, &state, Some(disconnect_monitor.disconnected()));
        drop(disconnect_monitor);
        write_response(
            &mut stream,
            &response.status,
            response.content_type,
            &response.body,
        )?;
        return Ok(());
    }

    if let Some(task) = audio_task {
        let disconnect_monitor = DisconnectMonitor::start(stream.try_clone()?)?;
        let response = handle_audio_request(
            task,
            headers.get("content-type").map(String::as_str),
            &body,
            &state,
            Some(disconnect_monitor.disconnected()),
        );
        drop(disconnect_monitor);
        write_response(
            &mut stream,
            &response.status,
            response.content_type,
            &response.body,
        )?;
        return Ok(());
    }

    if is_speech {
        let disconnect_monitor = DisconnectMonitor::start(stream.try_clone()?)?;
        let result = handle_speech_request(&body, &state, Some(disconnect_monitor.disconnected()));
        drop(disconnect_monitor);
        return match result {
            Ok(clip) => write_response(&mut stream, "200 OK", clip.content_type, &clip.audio),
            Err(response) => write_response(
                &mut stream,
                &response.status,
                response.content_type,
                &response.body,
            ),
        };
    }

    if let Some(task) = image_task {
        let disconnect_monitor = DisconnectMonitor::start(stream.try_clone()?)?;
        let response = handle_image_request(
            task,
            headers.get("content-type").map(String::as_str),
            &body,
            &state,
            Some(disconnect_monitor.disconnected()),
        );
        drop(disconnect_monitor);
        write_response(
            &mut stream,
            &response.status,
            response.content_type,
            &response.body,
        )?;
        return Ok(());
    }

    if let Some(task) = retrieval {
        let disconnect_monitor = DisconnectMonitor::start(stream.try_clone()?)?;
        let response =
            handle_retrieval_request(task, &body, &state, Some(disconnect_monitor.disconnected()));
        drop(disconnect_monitor);
        write_response(
            &mut stream,
            &response.status,
            response.content_type,
            &response.body,
        )?;
        return Ok(());
    }

    if let Some(task) = world_task {
        let disconnect_monitor = DisconnectMonitor::start(stream.try_clone()?)?;
        let response = handle_world_model_request(
            task,
            &body,
            &state,
            Some(disconnect_monitor.disconnected()),
        );
        drop(disconnect_monitor);
        write_response(
            &mut stream,
            &response.status,
            response.content_type,
            &response.body,
        )?;
        return Ok(());
    }

    let response = response_for_request(&request_line, &body, &state);
    write_response(
        &mut stream,
        &response.status,
        response.content_type,
        &response.body,
    )?;
    Ok(())
}

/// Rejects an upload from its declared length, before any of it is read.
fn oversized_upload_response(
    audio_task: Option<AudioTask>,
    max_text_body: Option<usize>,
    content_length: usize,
    limits: &crate::config::RequestLimits,
) -> Option<HttpResponse> {
    let max_audio_body = limits
        .max_audio_bytes
        .saturating_add(crate::audio::MULTIPART_OVERHEAD_BYTES);
    if audio_task.is_some() && content_length > max_audio_body {
        let error = crate::audio::AudioRequestError::too_large(limits.max_audio_bytes);
        return Some(json_error_response(
            error.status,
            error.code,
            &error.message,
        ));
    }
    match max_text_body {
        Some(maximum) if content_length > maximum => Some(json_error_response(
            "413 Payload Too Large",
            "REQUEST_TOO_LARGE",
            &format!("request body exceeds the maximum size of {maximum} bytes"),
        )),
        _ => None,
    }
}

/// Reads and drops the rest of a rejected upload. Closing a socket with unread
/// bytes resets the connection, and the client would lose the response.
fn discard_unread_upload(
    stream: &TcpStream,
    reader: &mut BufReader<&TcpStream>,
    content_length: usize,
) {
    let _ = stream.shutdown(std::net::Shutdown::Write);
    let _ = stream.set_read_timeout(Some(REJECTED_UPLOAD_READ_TIMEOUT));
    let deadline = Instant::now() + REJECTED_UPLOAD_TOTAL_TIMEOUT;
    let mut remaining = content_length;
    let mut chunk = [0_u8; 16 * 1024];
    while remaining > 0 && Instant::now() < deadline {
        match reader.read(&mut chunk) {
            Ok(0) | Err(_) => return,
            Ok(count) => remaining = remaining.saturating_sub(count),
        }
    }
}

fn read_headers(
    reader: &mut BufReader<&TcpStream>,
) -> Result<HashMap<String, String>, GatewayError> {
    let mut headers = HashMap::new();
    loop {
        let mut line = String::new();
        let bytes = reader.read_line(&mut line)?;
        if bytes == 0 || line == "\r\n" {
            break;
        }
        if let Some((name, value)) = line.split_once(':') {
            headers.insert(name.trim().to_ascii_lowercase(), value.trim().to_string());
        }
    }
    Ok(headers)
}

struct HttpResponse {
    status: String,
    content_type: &'static str,
    body: String,
}

fn response_for_request(request_line: &str, body: &[u8], state: &AppState) -> HttpResponse {
    let Some((method, path)) = parse_request_line(request_line) else {
        return not_found_response();
    };

    match (method, path.as_str()) {
        ("GET", "/live") => live_response(&state.runtime),
        ("GET", "/startup") => startup_response(&state.runtime),
        ("GET", "/ready") => readiness_response(&state.runtime),
        ("GET", "/health") => health_response(&state.runtime),
        ("GET", "/version") => version_response(),
        ("GET", path)
            if state.telemetry.enable_prometheus && path == state.telemetry.metrics_path =>
        {
            metrics_response(&state.runtime, &state.admission)
        }
        ("GET", "/models") => models_response(&state.runtime, state.vlm_model.as_deref()),
        ("POST", "/v1/chat/completions") => handle_chat_completion(body, state, None),
        ("POST", "/internal/benchmark/reset") => benchmark_reset_response(body, state),
        _ if method == "GET" && path.starts_with("/models/") && path.ends_with("/status") => {
            model_status_response(&state.runtime, &path, state.vlm_model.as_deref())
        }
        _ if method == "GET" && path.starts_with("/models/") && path.ends_with("/ready") => {
            model_ready_response(&state.runtime, &path, state.vlm_model.as_deref())
        }
        _ => not_found_response(),
    }
}

fn version_response() -> HttpResponse {
    HttpResponse {
        status: "200 OK".to_string(),
        content_type: "application/json",
        body: json!({ "gateway_version": env!("CARGO_PKG_VERSION") }).to_string(),
    }
}

fn request_streams(body: &[u8]) -> Option<bool> {
    serde_json::from_slice::<ChatCompletionHttpRequest>(body)
        .ok()
        .map(|request| request.stream.unwrap_or(false))
}

fn parse_request_line(request_line: &str) -> Option<(&str, String)> {
    let mut parts = request_line.split_whitespace();
    let method = parts.next()?;
    let path = parts.next()?;
    Some((method, path.to_string()))
}

fn live_response(runtime: &RuntimeState) -> HttpResponse {
    let body = json!({
        "status": "live",
        "uptime_seconds": runtime.started_at.elapsed().as_secs(),
        "pid": runtime.pid,
    })
    .to_string();
    HttpResponse {
        status: "200 OK".to_string(),
        content_type: "application/json",
        body,
    }
}

fn startup_response(runtime: &RuntimeState) -> HttpResponse {
    match runtime.snapshot() {
        Ok(status) if status.ready => HttpResponse {
            status: "200 OK".to_string(),
            content_type: "application/json",
            body: json!({ "status": "started" }).to_string(),
        },
        Ok(status) if status.state == ModelState::Failed => HttpResponse {
            status: "503 Service Unavailable".to_string(),
            content_type: "application/json",
            body: json!({
                "status": "failed",
                "phase": status.state,
                "elapsed_seconds": runtime.started_at.elapsed().as_secs(),
                "error": status.last_error,
            })
            .to_string(),
        },
        Ok(status) => HttpResponse {
            status: "200 OK".to_string(),
            content_type: "application/json",
            body: json!({
                "status": "starting",
                "phase": status.state,
                "elapsed_seconds": runtime.started_at.elapsed().as_secs(),
            })
            .to_string(),
        },
        Err(err) => internal_error_response(&err.to_string()),
    }
}

fn readiness_response(runtime: &RuntimeState) -> HttpResponse {
    match runtime.snapshot() {
        Ok(status) if status.ready => HttpResponse {
            status: "200 OK".to_string(),
            content_type: "application/json",
            body: json!({
                "status": "ready",
                "ready": true,
                "model": status.model,
                "revision": status.revision,
                "loaded_at": status.loaded_at,
                "device": status.device,
                "dtype": status.dtype,
                "warmup_passed": status.warmup_passed,
            })
            .to_string(),
        },
        Ok(status) => not_ready_response(&status),
        Err(err) => internal_error_response(&err.to_string()),
    }
}

fn health_response(runtime: &RuntimeState) -> HttpResponse {
    match runtime.snapshot() {
        Ok(status) if status.ready => HttpResponse {
            status: "200 OK".to_string(),
            content_type: "text/plain; charset=utf-8",
            body: "healthy".to_string(),
        },
        Ok(_) => HttpResponse {
            status: "503 Service Unavailable".to_string(),
            content_type: "text/plain; charset=utf-8",
            body: "unhealthy".to_string(),
        },
        Err(err) => internal_error_response(&err.to_string()),
    }
}

fn metrics_response(runtime: &RuntimeState, admission: &Arc<RequestAdmission>) -> HttpResponse {
    let queue_depth = match admission.snapshot() {
        Ok((_, waiting)) => waiting as u64,
        Err(response) => {
            return response;
        }
    };
    let body = runtime.metrics.render_prometheus(queue_depth);
    HttpResponse {
        status: "200 OK".to_string(),
        content_type: "text/plain; version=0.0.4; charset=utf-8",
        body,
    }
}

#[derive(serde::Deserialize)]
#[serde(default)]
struct BenchmarkResetRequest {
    clear_cache: bool,
    reset_counters: bool,
}

impl Default for BenchmarkResetRequest {
    fn default() -> Self {
        Self {
            clear_cache: true,
            reset_counters: true,
        }
    }
}

fn benchmark_reset_response(body: &[u8], state: &AppState) -> HttpResponse {
    if !state.runtime.benchmark_enabled() {
        return not_found_response();
    }
    let request = if body.is_empty() {
        BenchmarkResetRequest::default()
    } else {
        match serde_json::from_slice::<BenchmarkResetRequest>(body) {
            Ok(request) => request,
            Err(error) => {
                return json_error_response(
                    "400 Bad Request",
                    "INVALID_BENCHMARK_RESET",
                    &error.to_string(),
                );
            }
        }
    };
    let (active, waiting) = match state.admission.snapshot() {
        Ok(snapshot) => snapshot,
        Err(response) => return response,
    };
    if active != 0 || waiting != 0 {
        return json_error_response(
            "409 Conflict",
            "BENCHMARK_BUSY",
            "benchmark reset requires idle gateway admission and scheduler state",
        );
    }
    let backend = if let Some(backend) = &state.test_backend {
        backend.clone()
    } else {
        match state.runtime.worker_client.lock() {
            Ok(guard) => match guard.as_ref() {
                Some(client) => client.clone() as Arc<dyn ChatCompletionService>,
                None => {
                    return json_error_response(
                        "503 Service Unavailable",
                        "MODEL_NOT_READY",
                        "worker client is unavailable",
                    );
                }
            },
            Err(_) => {
                return json_error_response(
                    "500 Internal Server Error",
                    "WORKER_CLIENT_LOCK_POISONED",
                    "worker client lock poisoned",
                );
            }
        }
    };
    match backend.benchmark_reset(request.clear_cache, request.reset_counters) {
        Ok(reset_state) => {
            if request.reset_counters {
                state.runtime.metrics.reset_benchmark_counters();
            }
            HttpResponse {
                status: "200 OK".to_string(),
                content_type: "application/json",
                body: serde_json::to_string(&reset_state).unwrap_or_else(|_| "{}".to_string()),
            }
        }
        Err(GatewayError::BenchmarkBusy(message)) => {
            json_error_response("409 Conflict", "BENCHMARK_BUSY", &message)
        }
        Err(error) => json_error_response(
            "500 Internal Server Error",
            "BENCHMARK_RESET_FAILED",
            &error.to_string(),
        ),
    }
}

fn models_response(runtime: &RuntimeState, vlm_model: Option<&str>) -> HttpResponse {
    match runtime.snapshot() {
        Ok(status) => {
            let mut models = vec![status.summary()];
            if let Some(vlm) = vlm_model {
                if vlm != status.model {
                    let vlm_summary = runtime
                        .snapshot_vlm()
                        .ok()
                        .as_ref()
                        .map(|s| s.summary())
                        .unwrap_or(mlx_runtime_protocol::ModelSummary {
                            name: vlm.to_string(),
                            state: ModelState::NotLoaded,
                            ready: false,
                            revision: Some(vlm.to_string()),
                        });
                    models.push(vlm_summary);
                }
            }
            if let Ok(Some(transcription)) = runtime.snapshot_transcription() {
                models.push(transcription.summary());
            }
            HttpResponse {
                status: "200 OK".to_string(),
                content_type: "application/json",
                body: json!({ "models": models }).to_string(),
            }
        }
        Err(err) => internal_error_response(&err.to_string()),
    }
}

fn model_status_response(
    runtime: &RuntimeState,
    path: &str,
    vlm_model: Option<&str>,
) -> HttpResponse {
    match model_path_name(path).and_then(|name| lookup_model_status(runtime, &name, vlm_model)) {
        Some(status) => match status {
            Ok(status) => HttpResponse {
                status: "200 OK".to_string(),
                content_type: "application/json",
                body: serde_json::to_string(&status).unwrap_or_else(|_| {
                    "{\"error\":{\"message\":\"status serialization failed\"}}".to_string()
                }),
            },
            Err(err) => internal_error_response(&err.to_string()),
        },
        _ => not_found_response(),
    }
}

fn model_ready_response(
    runtime: &RuntimeState,
    path: &str,
    vlm_model: Option<&str>,
) -> HttpResponse {
    match model_path_name(path).and_then(|name| lookup_model_status(runtime, &name, vlm_model)) {
        Some(status) => match status {
            Ok(status) if status.ready => HttpResponse {
                status: "200 OK".to_string(),
                content_type: "application/json",
                body: json!({
                    "model": status.model,
                    "ready": true,
                    "state": status.state,
                })
                .to_string(),
            },
            Ok(status) => HttpResponse {
                status: "503 Service Unavailable".to_string(),
                content_type: "application/json",
                body: json!({
                    "model": status.model,
                    "ready": false,
                    "state": status.state,
                    "reason": readiness_reason(&status),
                })
                .to_string(),
            },
            Err(err) => internal_error_response(&err.to_string()),
        },
        _ => not_found_response(),
    }
}

/// Returns the lifecycle status of a served model by name, or `None` when the
/// name is not served by this gateway.
fn lookup_model_status(
    runtime: &RuntimeState,
    name: &str,
    vlm_model: Option<&str>,
) -> Option<Result<ModelStatus, GatewayError>> {
    if name == runtime_model_name(runtime) {
        return Some(runtime.snapshot());
    }
    if vlm_model == Some(name) {
        return Some(runtime.snapshot_vlm());
    }
    match runtime.snapshot_transcription() {
        Ok(Some(status)) if status.model == name => Some(Ok(status)),
        Ok(_) => None,
        Err(err) => Some(Err(err)),
    }
}

/// Maximum allowed length for an image URL string (matches Python worker).
const MAX_IMAGE_URL_LENGTH: usize = 4096;

/// Allowed hosts for loopback HTTP image URLs.
const LOOPBACK_HTTP_HOSTS: &[&str] = &["localhost", "127.0.0.1", "::1"];

fn validate_image_source(url: &str) -> Result<(), String> {
    if url.len() > MAX_IMAGE_URL_LENGTH {
        return Err(format!(
            "image URL exceeds maximum length of {} characters",
            MAX_IMAGE_URL_LENGTH
        ));
    }

    if url.starts_with("data:") {
        return Err(
            "unsupported image URL scheme 'data': must be one of https, http, or a local file path"
                .to_string(),
        );
    }

    let Some((scheme, rest)) = url.split_once("://") else {
        let path = Path::new(url);
        if !path.is_file() {
            return Err(format!(
                "local image path does not exist or is not a file: {}",
                url
            ));
        }
        return Ok(());
    };

    match scheme {
        "https" => Ok(()),
        "http" => {
            let host_port = rest.split('/').next().unwrap_or("");
            let host = if let Some(stripped) = host_port.strip_prefix('[') {
                stripped.split(']').next().unwrap_or(stripped)
            } else {
                host_port.split(':').next().unwrap_or(host_port)
            };
            if LOOPBACK_HTTP_HOSTS.contains(&host) {
                Ok(())
            } else {
                Err(format!(
                    "http image URLs must use localhost, 127.0.0.1, or ::1, got '{}': {}",
                    host, url
                ))
            }
        }
        other => Err(format!(
            "unsupported image URL scheme '{}': must be one of https, http, or a local file path",
            other
        )),
    }
}

fn count_message_images(messages: &[ChatMessage]) -> (bool, u64) {
    let mut image_count = 0u64;
    for msg in messages {
        if let MessageContent::Parts(parts) = &msg.content {
            for part in parts {
                if matches!(part, ContentPart::ImageUrl { .. }) {
                    image_count += 1;
                }
            }
        }
    }
    (image_count > 0, image_count)
}

fn native_local_image_paths_allowed(limits: &crate::config::RequestLimits) -> bool {
    limits.allow_local_image_paths
        || std::env::var("MLX_RUNTIME_VLM_ALLOW_LOCAL_PATHS")
            .ok()
            .is_some_and(|value| {
                matches!(
                    value.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "yes" | "on"
                )
            })
}

fn validate_native_image_source(url: &str, allow_local_paths: bool) -> Result<(), String> {
    if url.starts_with("data:") {
        let Some((header, payload)) = url.split_once(',') else {
            return Err("malformed data URI image source".to_string());
        };
        let lower_header = header.to_ascii_lowercase();
        if !lower_header.starts_with("data:image/") || !lower_header.ends_with(";base64") {
            return Err(
                "data URI image sources must use data:image/<type>;base64,<data>".to_string(),
            );
        }
        if payload.trim().is_empty() {
            return Err("base64 image payload must not be empty".to_string());
        }
        return Ok(());
    }

    if let Some((scheme, _rest)) = url.split_once("://") {
        return Err(format!(
            "unsupported image URL scheme '{scheme}': native-mlx disables remote image URLs by default; use a base64 data URI"
        ));
    }

    if !allow_local_paths {
        return Err(
            "local image paths are disabled by default; set limits.allow_local_image_paths or MLX_RUNTIME_VLM_ALLOW_LOCAL_PATHS=1 to opt in"
                .to_string(),
        );
    }

    let path = Path::new(url);
    if !path.is_file() {
        return Err(format!(
            "local image path does not exist or is not a file: {url}"
        ));
    }
    Ok(())
}

fn inspect_native_vlm_messages(
    messages: &[ChatMessage],
    allow_local_paths: bool,
) -> Result<(bool, u64), String> {
    let mut has_images = false;
    let mut image_count = 0u64;

    for msg in messages {
        if let MessageContent::Parts(parts) = &msg.content {
            for part in parts {
                if let ContentPart::ImageUrl { image_url } = part {
                    has_images = true;
                    image_count += 1;
                    validate_native_image_source(&image_url.url, allow_local_paths)?;
                }
            }
        }
    }

    Ok((has_images, image_count))
}

/// Inspect VLM messages in a single pass.
///
/// Returns `(has_images, image_count)` after validating image URL scheme/length.
fn inspect_vlm_messages(messages: &[ChatMessage]) -> Result<(bool, u64), String> {
    let mut has_images = false;
    let mut image_count = 0u64;

    for msg in messages {
        if let MessageContent::Parts(parts) = &msg.content {
            for part in parts {
                if let ContentPart::ImageUrl { image_url } = part {
                    has_images = true;
                    image_count += 1;

                    validate_image_source(&image_url.url)?;
                }
            }
        }
    }

    Ok((has_images, image_count))
}

fn handle_chat_completion(
    body: &[u8],
    state: &AppState,
    disconnected: Option<Arc<AtomicBool>>,
) -> HttpResponse {
    if let Err(response) = require_endpoint(ModelEndpoint::Chat, state) {
        return response;
    }
    let request = match serde_json::from_slice::<ChatCompletionHttpRequest>(body) {
        Ok(request) => request,
        Err(err) => {
            return json_error_response(
                "400 Bad Request",
                "INVALID_REQUEST",
                &format!("invalid JSON body: {err}"),
            );
        }
    };

    let (has_images, image_count) = count_message_images(&request.messages);
    let is_vlm = state.vlm_model.as_deref() == Some(&request.model);

    let status = match if is_vlm {
        state.runtime.snapshot_vlm()
    } else {
        state.runtime.snapshot()
    } {
        Ok(status) => status,
        Err(err) => return internal_error_response(&err.to_string()),
    };

    if !status.ready {
        return not_ready_error(&status);
    }

    let is_native_vlm = !is_vlm && status.supports_images;
    if has_images && !is_vlm && !is_native_vlm {
        let msg = if state.vlm_model.is_some() {
            "image content requires a VLM-capable model, but requested model is not VLM"
        } else {
            "image content requires a VLM-capable model which is not configured"
        };
        return json_error_response("400 Bad Request", "VLM_NOT_CONFIGURED", msg);
    }

    if has_images {
        let validation = if is_native_vlm {
            inspect_native_vlm_messages(
                &request.messages,
                native_local_image_paths_allowed(&state.limits),
            )
        } else {
            inspect_vlm_messages(&request.messages)
        };
        if let Err(message) = validation {
            return json_error_response("400 Bad Request", "INVALID_IMAGE_URL", &message);
        }
    }

    if has_images && image_count > state.limits.max_vlm_images as u64 {
        return json_error_response(
            "400 Bad Request",
            "TOO_MANY_IMAGES",
            &format!(
                "VLM request contains {} images, maximum allowed is {}",
                image_count, state.limits.max_vlm_images
            ),
        );
    }

    let worker_request = match request.into_worker_request(
        &state.generation,
        &state.limits,
        &state.model,
        state.vlm_model.as_deref(),
    ) {
        Ok(request) => request,
        Err(message) => return json_error_response("400 Bad Request", "INVALID_REQUEST", &message),
    };
    if is_vlm {
        if let Err(err) = reject_vlm_tools(&worker_request) {
            return gateway_error_response(&err);
        }
    }

    let queue_started_at = Instant::now();
    let _permit = match state.admission.acquire_until(disconnected.as_deref()) {
        Ok(Some(permit)) => permit,
        Ok(None) => {
            return HttpResponse {
                status: "499 Client Closed Request".to_string(),
                content_type: "application/json",
                body: String::new(),
            };
        }
        Err(response) => {
            if response.status.starts_with("429") {
                state.runtime.metrics.increment_queue_rejected_total();
            }
            return response;
        }
    };
    let queue_time_ms = queue_started_at.elapsed().as_millis() as u64;
    record_gateway_queue_wait(
        &state.runtime,
        if is_vlm { "vlm" } else { "text" },
        queue_time_ms,
    );
    let worker_model = worker_request.model.clone();
    let request_tracker = Arc::new(RequestTracker::new(
        state.runtime.metrics.clone(),
        worker_request.request_id.clone(),
        worker_model,
        worker_request.max_tokens,
        false,
        queue_time_ms,
        is_vlm,
        image_count,
    ));

    let backend = if let Some(backend) = &state.test_backend {
        Some(backend.clone())
    } else {
        match state.runtime.worker_client.lock() {
            Ok(guard) => guard
                .as_ref()
                .map(|client| client.clone() as Arc<dyn ChatCompletionService>),
            Err(_) => {
                request_tracker.finish(
                    0,
                    0,
                    None,
                    false,
                    Some("worker client lock poisoned".to_string()),
                );
                return json_error_response(
                    "500 Internal Server Error",
                    "WORKER_CLIENT_LOCK_POISONED",
                    "worker client lock poisoned",
                );
            }
        }
    };

    let Some(backend) = backend else {
        request_tracker.finish(0, 0, None, false, Some("backend unavailable".to_string()));
        return not_ready_error(&status);
    };

    let cancel_on_disconnect = DisconnectCancellation::start(
        disconnected.clone(),
        backend.clone(),
        worker_request.request_id.clone(),
    );

    let response = match backend.complete(worker_request) {
        Ok(response) => {
            request_tracker.finish(
                response.prompt_tokens as u64,
                response.completion_tokens as u64,
                Some(response.finish_reason.clone()),
                false,
                None,
            );
            let body = serde_json::to_string(&ChatCompletionHttpResponse::from(response))
                .unwrap_or_else(|_| {
                    "{\"error\":{\"message\":\"response serialization failed\"}}".to_string()
                });
            HttpResponse {
                status: "200 OK".to_string(),
                content_type: "application/json",
                body,
            }
        }
        Err(err) => {
            if is_vlm {
                track_vlm_lifecycle_failure(&state.runtime, &err);
            }
            request_tracker.finish(0, 0, None, false, Some(err.to_string()));
            gateway_error_response(&err)
        }
    };

    drop(cancel_on_disconnect);

    if disconnected
        .as_ref()
        .is_some_and(|flag| flag.load(Ordering::Relaxed))
    {
        request_tracker.finish(0, 0, None, true, None);
    }

    response
}

/// An endpoint whose availability depends on the loaded model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModelEndpoint {
    Chat,
    Transcription,
    Speech,
    Images,
    Embeddings,
    Rerank,
    WorldModel,
}

/// Checks that the loaded model serves `endpoint` and returns the main model's
/// status.
///
/// Until the worker reports the model kind, an endpoint that might turn out to
/// be served answers 503, so a client does not take a starting instance for a
/// wrongly configured one.
fn require_endpoint(
    endpoint: ModelEndpoint,
    state: &AppState,
) -> Result<ModelStatus, HttpResponse> {
    let status = state
        .runtime
        .snapshot()
        .map_err(|err| internal_error_response(&err.to_string()))?;
    let kind = match status.kind {
        Some(kind) => kind,
        None if status.ready || endpoint == ModelEndpoint::Chat => ModelKind::Chat,
        None if endpoint == ModelEndpoint::Transcription && state.transcription_model.is_some() => {
            ModelKind::Chat
        }
        None => return Err(not_ready_error(&status)),
    };
    match (kind, endpoint) {
        (ModelKind::Chat, ModelEndpoint::Chat)
        | (ModelKind::SpeechToText, ModelEndpoint::Transcription)
        | (ModelKind::TextToSpeech, ModelEndpoint::Speech)
        | (ModelKind::ImageGeneration, ModelEndpoint::Images)
        | (ModelKind::Embedding, ModelEndpoint::Embeddings)
        | (ModelKind::Rerank, ModelEndpoint::Rerank)
        | (ModelKind::WorldModel, ModelEndpoint::WorldModel) => Ok(status),
        (ModelKind::Chat, ModelEndpoint::Transcription) if state.transcription_model.is_some() => {
            Ok(status)
        }
        (ModelKind::Chat, ModelEndpoint::Transcription) => Err(json_error_response(
            "404 Not Found",
            "TRANSCRIPTION_NOT_CONFIGURED",
            "no transcription model is configured; serve one with --model or start the server with --transcription-model",
        )),
        (kind, _) => Err(json_error_response(
            "404 Not Found",
            "ENDPOINT_NOT_SERVED",
            &format!(
                "this instance serves a {} model, which does not provide this endpoint",
                match kind {
                    ModelKind::Chat => "chat",
                    ModelKind::SpeechToText => "speech-to-text",
                    ModelKind::TextToSpeech => "text-to-speech",
                    ModelKind::Embedding => "embedding",
                    ModelKind::Rerank => "rerank",
                    ModelKind::ImageGeneration => "image generation",
                    ModelKind::WorldModel => "world",
                }
            ),
        )),
    }
}

/// Waits for an execution slot and returns it with the time spent waiting.
fn admit_standalone_request(
    state: &AppState,
    modality: &str,
    disconnected: Option<&AtomicBool>,
) -> Result<(RequestPermit, u64), HttpResponse> {
    let queue_started_at = Instant::now();
    match state.admission.acquire_until(disconnected) {
        Ok(Some(permit)) => {
            let queue_time_ms = queue_started_at.elapsed().as_millis() as u64;
            record_gateway_queue_wait(&state.runtime, modality, queue_time_ms);
            Ok((permit, queue_time_ms))
        }
        Ok(None) => Err(HttpResponse {
            status: "499 Client Closed Request".to_string(),
            content_type: "application/json",
            body: String::new(),
        }),
        Err(response) => {
            if response.status.starts_with("429") {
                state.runtime.metrics.increment_queue_rejected_total();
            }
            Err(response)
        }
    }
}

fn standalone_backend(state: &AppState) -> Option<Arc<dyn ChatCompletionService>> {
    if let Some(backend) = &state.test_backend {
        return Some(backend.clone());
    }
    let guard = state.runtime.worker_client.lock().ok()?;
    guard
        .as_ref()
        .map(|client| client.clone() as Arc<dyn ChatCompletionService>)
}

/// Maps a worker failure of an instance whose only model is not a chat model.
fn standalone_model_error_response(err: &GatewayError) -> HttpResponse {
    match err {
        GatewayError::Protocol(message) => {
            json_error_response("502 Bad Gateway", "MODEL_FAILED", message)
        }
        err => gateway_error_response(err),
    }
}

fn handle_audio_request(
    task: AudioTask,
    content_type: Option<&str>,
    body: &[u8],
    state: &AppState,
    disconnected: Option<Arc<AtomicBool>>,
) -> HttpResponse {
    let main_status = match require_endpoint(ModelEndpoint::Transcription, state) {
        Ok(status) => status,
        Err(response) => return response,
    };
    let is_standalone = main_status.kind == Some(ModelKind::SpeechToText);
    let configured_model = match state.transcription_model.as_deref() {
        Some(model) if !is_standalone => model,
        _ => state.model.as_str(),
    };
    let audio_request = match crate::audio::parse_audio_request(
        task,
        content_type,
        body,
        state.limits.max_audio_bytes,
    ) {
        Ok(request) => request,
        Err(error) => return json_error_response(error.status, error.code, &error.message),
    };
    if audio_request.request.model != configured_model {
        return json_error_response(
            "400 Bad Request",
            "INVALID_REQUEST",
            &format!(
                "requested model '{}' does not match configured transcription model '{}'",
                audio_request.request.model, configured_model
            ),
        );
    }
    let status = if is_standalone {
        main_status
    } else {
        match state.runtime.snapshot_transcription() {
            Ok(Some(status)) => status,
            Ok(None) => ModelStatus::new(configured_model),
            Err(err) => return internal_error_response(&err.to_string()),
        }
    };
    if !status.ready {
        return not_ready_error(&status);
    }

    let (_permit, queue_time_ms) =
        match admit_standalone_request(state, "audio", disconnected.as_deref()) {
            Ok(admitted) => admitted,
            Err(response) => return response,
        };
    let request_tracker = RequestTracker::new(
        state.runtime.metrics.clone(),
        audio_request.request.request_id.clone(),
        audio_request.request.model.clone(),
        0,
        false,
        queue_time_ms,
        false,
        0,
    );
    let Some(backend) = standalone_backend(state) else {
        request_tracker.finish(0, 0, None, false, Some("backend unavailable".to_string()));
        return not_ready_error(&status);
    };

    let cancel_on_disconnect = DisconnectCancellation::start(
        disconnected.clone(),
        backend.clone(),
        audio_request.request.request_id.clone(),
    );
    let result = backend.transcribe(audio_request.request.clone());
    drop(cancel_on_disconnect);
    let cancelled = disconnected
        .as_ref()
        .is_some_and(|flag| flag.load(Ordering::Relaxed));

    match result {
        Ok(response) => {
            request_tracker.finish(0, 0, Some("stop".to_string()), cancelled, None);
            let rendered = crate::audio::render_response(&response, &audio_request);
            HttpResponse {
                status: "200 OK".to_string(),
                content_type: rendered.content_type,
                body: rendered.body,
            }
        }
        Err(err) => {
            request_tracker.finish(0, 0, None, cancelled, Some(err.to_string()));
            if is_standalone {
                standalone_model_error_response(&err)
            } else {
                gateway_error_response(&err)
            }
        }
    }
}

fn handle_speech_request(
    body: &[u8],
    state: &AppState,
    disconnected: Option<Arc<AtomicBool>>,
) -> Result<crate::speech::SpeechClip, HttpResponse> {
    let status = require_endpoint(ModelEndpoint::Speech, state)?;
    let request = crate::speech::parse_speech_request(body)
        .map_err(|message| json_error_response("400 Bad Request", "INVALID_REQUEST", &message))?;
    if request.model != state.model {
        return Err(json_error_response(
            "400 Bad Request",
            "INVALID_REQUEST",
            &format!(
                "requested model does not match the configured model '{}'",
                state.model
            ),
        ));
    }
    if !status.ready {
        return Err(not_ready_error(&status));
    }

    let (_permit, queue_time_ms) =
        admit_standalone_request(state, "audio", disconnected.as_deref())?;
    let request_tracker = RequestTracker::new(
        state.runtime.metrics.clone(),
        request.request_id.clone(),
        request.model.clone(),
        0,
        false,
        queue_time_ms,
        false,
        0,
    );
    let Some(backend) = standalone_backend(state) else {
        request_tracker.finish(0, 0, None, false, Some("backend unavailable".to_string()));
        return Err(not_ready_error(&status));
    };

    let cancel_on_disconnect = DisconnectCancellation::start(
        disconnected.clone(),
        backend.clone(),
        request.request_id.clone(),
    );
    let format = request.response_format;
    let result = backend.synthesize(request).and_then(|response| {
        crate::speech::decode_clip(&response, format)
            .ok_or_else(|| GatewayError::Protocol("worker returned no audio".to_string()))
    });
    drop(cancel_on_disconnect);
    let cancelled = disconnected
        .as_ref()
        .is_some_and(|flag| flag.load(Ordering::Relaxed));

    match result {
        Ok(clip) => {
            request_tracker.finish(0, 0, Some("stop".to_string()), cancelled, None);
            Ok(clip)
        }
        Err(err) => {
            request_tracker.finish(0, 0, None, cancelled, Some(err.to_string()));
            Err(standalone_model_error_response(&err))
        }
    }
}

fn handle_image_request(
    task: ImageTask,
    content_type: Option<&str>,
    body: &[u8],
    state: &AppState,
    disconnected: Option<Arc<AtomicBool>>,
) -> HttpResponse {
    let status = match require_endpoint(ModelEndpoint::Images, state) {
        Ok(status) => status,
        Err(response) => return response,
    };
    let request = match task.parse(content_type, body) {
        Ok(request) => request,
        Err(message) => return json_error_response("400 Bad Request", "INVALID_REQUEST", &message),
    };
    if request.model != state.model {
        return json_error_response(
            "400 Bad Request",
            "INVALID_REQUEST",
            &format!(
                "requested model does not match the configured model '{}'",
                state.model
            ),
        );
    }
    if !status.ready {
        return not_ready_error(&status);
    }

    let (_permit, queue_time_ms) =
        match admit_standalone_request(state, "image", disconnected.as_deref()) {
            Ok(admitted) => admitted,
            Err(response) => return response,
        };
    let request_tracker = RequestTracker::new(
        state.runtime.metrics.clone(),
        request.request_id.clone(),
        request.model.clone(),
        0,
        false,
        queue_time_ms,
        false,
        0,
    );
    let Some(backend) = standalone_backend(state) else {
        request_tracker.finish(0, 0, None, false, Some("backend unavailable".to_string()));
        return not_ready_error(&status);
    };

    let cancel_on_disconnect = DisconnectCancellation::start(
        disconnected.clone(),
        backend.clone(),
        request.request_id.clone(),
    );
    let result = backend.generate_images(request);
    drop(cancel_on_disconnect);
    let cancelled = disconnected
        .as_ref()
        .is_some_and(|flag| flag.load(Ordering::Relaxed));

    match result {
        Ok(response) => {
            request_tracker.finish(0, 0, Some("stop".to_string()), cancelled, None);
            HttpResponse {
                status: "200 OK".to_string(),
                content_type: "application/json",
                body: crate::images::render_response(&response),
            }
        }
        Err(err) => {
            request_tracker.finish(0, 0, None, cancelled, Some(err.to_string()));
            standalone_model_error_response(&err)
        }
    }
}

/// Largest accepted body of an embedding or rerank request.
const MAX_RETRIEVAL_BODY_BYTES: usize = 16 * 1024 * 1024;

/// A request that reads texts and returns numbers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RetrievalTask {
    Embed,
    Rerank,
}

impl RetrievalTask {
    fn from_request_line(request_line: &str) -> Option<Self> {
        if crate::embeddings::is_embeddings_route(request_line) {
            Some(Self::Embed)
        } else if crate::rerank::is_rerank_route(request_line) {
            Some(Self::Rerank)
        } else {
            None
        }
    }
}

fn handle_retrieval_request(
    task: RetrievalTask,
    body: &[u8],
    state: &AppState,
    disconnected: Option<Arc<AtomicBool>>,
) -> HttpResponse {
    match task {
        RetrievalTask::Embed => embed_texts(body, state, disconnected),
        RetrievalTask::Rerank => rerank_documents(body, state, disconnected),
    }
    .map_or_else(
        |response| response,
        |body| HttpResponse {
            status: "200 OK".to_string(),
            content_type: "application/json",
            body,
        },
    )
}

fn embed_texts(
    body: &[u8],
    state: &AppState,
    disconnected: Option<Arc<AtomicBool>>,
) -> Result<String, HttpResponse> {
    let status = require_endpoint(ModelEndpoint::Embeddings, state)?;
    let (request, format) = crate::embeddings::parse_embedding_request(body)
        .map_err(|message| json_error_response("400 Bad Request", "INVALID_REQUEST", &message))?;
    let expected = request.inputs.len();
    let (model, request_id) = (request.model.clone(), request.request_id.clone());
    run_retrieval(
        &model,
        &request_id,
        &status,
        state,
        disconnected,
        |backend| {
            let response = backend.embed(request)?;
            crate::embeddings::render_embeddings(&response, format, expected)
                .map(|body| (body, response.prompt_tokens))
                .ok_or_else(|| {
                    GatewayError::Protocol("worker returned malformed vectors".to_string())
                })
        },
    )
}

fn rerank_documents(
    body: &[u8],
    state: &AppState,
    disconnected: Option<Arc<AtomicBool>>,
) -> Result<String, HttpResponse> {
    let status = require_endpoint(ModelEndpoint::Rerank, state)?;
    let (request, options) = crate::rerank::parse_rerank_request(body)
        .map_err(|message| json_error_response("400 Bad Request", "INVALID_REQUEST", &message))?;
    let documents = request.documents.clone();
    let (model, request_id) = (request.model.clone(), request.request_id.clone());
    run_retrieval(
        &model,
        &request_id,
        &status,
        state,
        disconnected,
        |backend| {
            let response = backend.rerank(request)?;
            crate::rerank::render_ranking(&response, &documents, options)
                .map(|body| (body, response.prompt_tokens))
                .ok_or_else(|| {
                    GatewayError::Protocol("worker returned malformed scores".to_string())
                })
        },
    )
}

/// Admits one validated retrieval request, runs it, and returns its body.
/// `run` returns the body and the number of tokens the model read.
fn run_retrieval(
    model: &str,
    request_id: &str,
    status: &ModelStatus,
    state: &AppState,
    disconnected: Option<Arc<AtomicBool>>,
    run: impl FnOnce(&dyn ChatCompletionService) -> Result<(String, u32), GatewayError>,
) -> Result<String, HttpResponse> {
    if model != state.model {
        return Err(json_error_response(
            "400 Bad Request",
            "INVALID_REQUEST",
            &format!(
                "requested model does not match the configured model '{}'",
                state.model
            ),
        ));
    }
    if !status.ready {
        return Err(not_ready_error(status));
    }
    let (_permit, queue_time_ms) =
        admit_standalone_request(state, "text", disconnected.as_deref())?;
    let request_tracker = RequestTracker::new(
        state.runtime.metrics.clone(),
        request_id.to_string(),
        model.to_string(),
        0,
        false,
        queue_time_ms,
        false,
        0,
    );
    let Some(backend) = standalone_backend(state) else {
        request_tracker.finish(0, 0, None, false, Some("backend unavailable".to_string()));
        return Err(not_ready_error(status));
    };
    let cancel_on_disconnect = DisconnectCancellation::start(
        disconnected.clone(),
        backend.clone(),
        request_id.to_string(),
    );
    let result = run(backend.as_ref());
    drop(cancel_on_disconnect);
    let cancelled = disconnected
        .as_ref()
        .is_some_and(|flag| flag.load(Ordering::Relaxed));
    match result {
        Ok((body, prompt_tokens)) => {
            request_tracker.finish(
                u64::from(prompt_tokens),
                0,
                Some("stop".to_string()),
                cancelled,
                None,
            );
            Ok(body)
        }
        Err(err) => {
            request_tracker.finish(0, 0, None, cancelled, Some(err.to_string()));
            Err(standalone_model_error_response(&err))
        }
    }
}

fn handle_world_model_request(
    task: WorldTask,
    body: &[u8],
    state: &AppState,
    disconnected: Option<Arc<AtomicBool>>,
) -> HttpResponse {
    match task {
        WorldTask::Encode => encode_world(body, state, disconnected),
        WorldTask::Predict => predict_world(body, state, disconnected),
        WorldTask::Plan => plan_world(body, state, disconnected),
    }
    .map_or_else(
        |response| response,
        |body| HttpResponse {
            status: "200 OK".to_string(),
            content_type: "application/json",
            body,
        },
    )
}

fn encode_world(
    body: &[u8],
    state: &AppState,
    disconnected: Option<Arc<AtomicBool>>,
) -> Result<String, HttpResponse> {
    let status = require_endpoint(ModelEndpoint::WorldModel, state)?;
    let (request, format) = crate::world_model::parse_encode_request(body)
        .map_err(|message| json_error_response("400 Bad Request", "INVALID_REQUEST", &message))?;
    let (model, request_id) = (request.model.clone(), request.request_id.clone());
    run_world_model(
        &model,
        &request_id,
        &status,
        state,
        disconnected,
        |backend| {
            let response = backend.world_encode(request)?;
            crate::world_model::render_encode_response(&response, format).ok_or_else(|| {
                GatewayError::Protocol("worker returned malformed latent tensor".to_string())
            })
        },
    )
}

fn predict_world(
    body: &[u8],
    state: &AppState,
    disconnected: Option<Arc<AtomicBool>>,
) -> Result<String, HttpResponse> {
    let status = require_endpoint(ModelEndpoint::WorldModel, state)?;
    let (request, format) = crate::world_model::parse_predict_request(body)
        .map_err(|message| json_error_response("400 Bad Request", "INVALID_REQUEST", &message))?;
    let (model, request_id) = (request.model.clone(), request.request_id.clone());
    run_world_model(
        &model,
        &request_id,
        &status,
        state,
        disconnected,
        |backend| {
            let response = backend.world_predict(request)?;
            crate::world_model::render_predict_response(&response, format).ok_or_else(|| {
                GatewayError::Protocol("worker returned malformed prediction".to_string())
            })
        },
    )
}

fn plan_world(
    body: &[u8],
    state: &AppState,
    disconnected: Option<Arc<AtomicBool>>,
) -> Result<String, HttpResponse> {
    let status = require_endpoint(ModelEndpoint::WorldModel, state)?;
    let request = crate::world_model::parse_plan_request(body)
        .map_err(|message| json_error_response("400 Bad Request", "INVALID_REQUEST", &message))?;
    let (model, request_id) = (request.model.clone(), request.request_id.clone());
    run_world_model(
        &model,
        &request_id,
        &status,
        state,
        disconnected,
        |backend| {
            let response = backend.world_plan(request)?;
            crate::world_model::render_plan_response(&response)
                .ok_or_else(|| GatewayError::Protocol("worker returned malformed plan".to_string()))
        },
    )
}

/// Admits one validated world-model request, runs it, and returns its JSON body.
fn run_world_model(
    model: &str,
    request_id: &str,
    status: &ModelStatus,
    state: &AppState,
    disconnected: Option<Arc<AtomicBool>>,
    run: impl FnOnce(&dyn ChatCompletionService) -> Result<String, GatewayError>,
) -> Result<String, HttpResponse> {
    if model != state.model {
        return Err(json_error_response(
            "400 Bad Request",
            "INVALID_REQUEST",
            &format!(
                "requested model does not match the configured model '{}'",
                state.model
            ),
        ));
    }
    if !status.ready {
        return Err(not_ready_error(status));
    }
    let (_permit, queue_time_ms) =
        admit_standalone_request(state, "world", disconnected.as_deref())?;
    let request_tracker = RequestTracker::new(
        state.runtime.metrics.clone(),
        request_id.to_string(),
        model.to_string(),
        0,
        false,
        queue_time_ms,
        false,
        0,
    );
    let Some(backend) = standalone_backend(state) else {
        request_tracker.finish(0, 0, None, false, Some("backend unavailable".to_string()));
        return Err(not_ready_error(status));
    };
    let cancel_on_disconnect = DisconnectCancellation::start(
        disconnected.clone(),
        backend.clone(),
        request_id.to_string(),
    );
    let result = run(backend.as_ref());
    drop(cancel_on_disconnect);
    let cancelled = disconnected
        .as_ref()
        .is_some_and(|flag| flag.load(Ordering::Relaxed));
    match result {
        Ok(body) => {
            request_tracker.finish(0, 0, Some("stop".to_string()), cancelled, None);
            Ok(body)
        }
        Err(err) => {
            request_tracker.finish(0, 0, None, cancelled, Some(err.to_string()));
            Err(standalone_model_error_response(&err))
        }
    }
}

fn stream_chat_completion(
    stream: &mut TcpStream,
    body: &[u8],
    state: &AppState,
) -> Result<(), GatewayError> {
    let disconnect_monitor = DisconnectMonitor::start(stream.try_clone()?)?;
    let result = stream_chat_completion_with_disconnect(
        stream,
        body,
        state,
        Some(disconnect_monitor.disconnected()),
    );
    drop(disconnect_monitor);
    result
}

fn stream_chat_completion_with_disconnect<W: Write>(
    writer: &mut W,
    body: &[u8],
    state: &AppState,
    disconnected: Option<Arc<AtomicBool>>,
) -> Result<(), GatewayError> {
    if let Err(response) = require_endpoint(ModelEndpoint::Chat, state) {
        return write_response(
            writer,
            &response.status,
            response.content_type,
            &response.body,
        );
    }
    let request = match serde_json::from_slice::<ChatCompletionHttpRequest>(body) {
        Ok(request) => request,
        Err(err) => {
            let response = json_error_response(
                "400 Bad Request",
                "INVALID_REQUEST",
                &format!("invalid JSON body: {err}"),
            );
            return write_response(
                writer,
                &response.status,
                response.content_type,
                &response.body,
            );
        }
    };

    let (has_images, image_count) = count_message_images(&request.messages);
    let is_vlm = state.vlm_model.as_deref() == Some(&request.model);

    let status = if is_vlm {
        state
            .runtime
            .snapshot_vlm()
            .map_err(|err| GatewayError::Protocol(err.to_string()))?
    } else {
        state
            .runtime
            .snapshot()
            .map_err(|err| GatewayError::Protocol(err.to_string()))?
    };

    if !status.ready {
        let response = not_ready_error(&status);
        return write_response(
            writer,
            &response.status,
            response.content_type,
            &response.body,
        );
    }

    let is_native_vlm = !is_vlm && status.supports_images;
    if has_images && !is_vlm && !is_native_vlm {
        let msg = if state.vlm_model.is_some() {
            "image content requires a VLM-capable model, but requested model is not VLM"
        } else {
            "image content requires a VLM-capable model which is not configured"
        };
        let response = json_error_response("400 Bad Request", "VLM_NOT_CONFIGURED", msg);
        return write_response(
            writer,
            &response.status,
            response.content_type,
            &response.body,
        );
    }

    if has_images {
        let validation = if is_native_vlm {
            inspect_native_vlm_messages(
                &request.messages,
                native_local_image_paths_allowed(&state.limits),
            )
        } else {
            inspect_vlm_messages(&request.messages)
        };
        if let Err(message) = validation {
            let response = json_error_response("400 Bad Request", "INVALID_IMAGE_URL", &message);
            return write_response(
                writer,
                &response.status,
                response.content_type,
                &response.body,
            );
        }
    }

    if has_images && image_count > state.limits.max_vlm_images as u64 {
        let response = json_error_response(
            "400 Bad Request",
            "TOO_MANY_IMAGES",
            &format!(
                "VLM request contains {} images, maximum allowed is {}",
                image_count, state.limits.max_vlm_images
            ),
        );
        return write_response(
            writer,
            &response.status,
            response.content_type,
            &response.body,
        );
    }

    let emit_usage = request
        .stream_options
        .as_ref()
        .is_some_and(|options| options.include_usage);

    let worker_request = match request.into_worker_request(
        &state.generation,
        &state.limits,
        &state.model,
        state.vlm_model.as_deref(),
    ) {
        Ok(request) => request,
        Err(message) => {
            let response = json_error_response("400 Bad Request", "INVALID_REQUEST", &message);
            return write_response(
                writer,
                &response.status,
                response.content_type,
                &response.body,
            );
        }
    };
    if is_vlm {
        if let Err(err) = reject_vlm_tools(&worker_request) {
            let response = gateway_error_response(&err);
            return write_response(
                writer,
                &response.status,
                response.content_type,
                &response.body,
            );
        }
    }

    let queue_started_at = Instant::now();
    let _permit = match state.admission.acquire_until(disconnected.as_deref()) {
        Ok(Some(permit)) => permit,
        Ok(None) => {
            return Ok(());
        }
        Err(response) => {
            if response.status.starts_with("429") {
                state.runtime.metrics.increment_queue_rejected_total();
            }
            return write_response(
                writer,
                &response.status,
                response.content_type,
                &response.body,
            );
        }
    };
    let queue_time_ms = queue_started_at.elapsed().as_millis() as u64;
    record_gateway_queue_wait(
        &state.runtime,
        if is_vlm { "vlm" } else { "text" },
        queue_time_ms,
    );
    let worker_model = worker_request.model.clone();
    let sse_model = worker_model.clone();
    let request_tracker = Arc::new(RequestTracker::new(
        state.runtime.metrics.clone(),
        worker_request.request_id.clone(),
        worker_model,
        worker_request.max_tokens,
        true,
        queue_time_ms,
        is_vlm,
        image_count,
    ));

    let backend = if let Some(backend) = &state.test_backend {
        Some(backend.clone())
    } else {
        match state.runtime.worker_client.lock() {
            Ok(guard) => guard
                .as_ref()
                .map(|client| client.clone() as Arc<dyn ChatCompletionService>),
            Err(_) => {
                request_tracker.finish(
                    0,
                    0,
                    None,
                    false,
                    Some("worker client lock poisoned".to_string()),
                );
                let response = json_error_response(
                    "500 Internal Server Error",
                    "WORKER_CLIENT_LOCK_POISONED",
                    "worker client lock poisoned",
                );
                return write_response(
                    writer,
                    &response.status,
                    response.content_type,
                    &response.body,
                );
            }
        }
    };

    let Some(backend) = backend else {
        request_tracker.finish(0, 0, None, false, Some("backend unavailable".to_string()));
        let response = not_ready_error(&status);
        return write_response(
            writer,
            &response.status,
            response.content_type,
            &response.body,
        );
    };

    let created = stream_completion_created();
    let model = sse_model;
    let request_id = worker_request.request_id.clone();
    let mut stream_started = false;
    let cancel_on_disconnect =
        DisconnectCancellation::start(disconnected.clone(), backend.clone(), request_id.clone());
    let disconnect_on_write = disconnected.clone();

    let mut on_delta = |delta: ChatCompletionDelta| -> Result<(), GatewayError> {
        request_tracker.record_first_delta();
        let event = json!({
            "id": format!("chatcmpl-{}", request_id),
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "delta": chunk_delta(&delta),
                "finish_reason": null,
            }],
        });
        let write_result = if !stream_started {
            stream_started = true;
            write!(
                writer,
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\ndata: {}\n\n",
                event
            )
        } else {
            write!(writer, "data: {}\n\n", event)
        };
        if let Err(err) = write_result {
            if let Some(flag) = disconnect_on_write.as_ref() {
                flag.store(true, Ordering::Relaxed);
                return Ok(());
            }
            return Err(GatewayError::Io(err));
        }
        if let Err(err) = writer.flush() {
            if let Some(flag) = disconnect_on_write.as_ref() {
                flag.store(true, Ordering::Relaxed);
                return Ok(());
            }
            return Err(GatewayError::Io(err));
        }
        Ok(())
    };

    let response = match backend.stream(worker_request, &mut on_delta) {
        Ok(response) => response,
        Err(err) => {
            if is_vlm {
                track_vlm_lifecycle_failure(&state.runtime, &err);
            }
            drop(cancel_on_disconnect);
            let _ = backend.cancel(&request_id);
            if disconnected
                .as_ref()
                .is_some_and(|flag| flag.load(Ordering::Relaxed))
            {
                request_tracker.finish(0, 0, None, true, None);
                return Ok(());
            }
            request_tracker.finish(0, 0, None, false, Some(err.to_string()));
            return match err {
                GatewayError::InvalidRequest(message) if !stream_started => {
                    let response =
                        json_error_response("400 Bad Request", "INVALID_REQUEST", &message);
                    write_response(
                        writer,
                        &response.status,
                        response.content_type,
                        &response.body,
                    )
                }
                other if !stream_started => {
                    let response = gateway_error_response(&other);
                    write_response(
                        writer,
                        &response.status,
                        response.content_type,
                        &response.body,
                    )
                }
                GatewayError::InvalidRequest(message) => Err(GatewayError::Protocol(message)),
                other => Err(other),
            };
        }
    };
    drop(cancel_on_disconnect);
    if disconnected
        .as_ref()
        .is_some_and(|flag| flag.load(Ordering::Relaxed))
    {
        request_tracker.finish(
            response.prompt_tokens as u64,
            response.completion_tokens as u64,
            Some(response.finish_reason.clone()),
            true,
            None,
        );
        return Ok(());
    }
    ensure_sse_stream_started(writer, &mut stream_started)?;
    request_tracker.finish(
        response.prompt_tokens as u64,
        response.completion_tokens as u64,
        Some(response.finish_reason.clone()),
        false,
        None,
    );
    let done_event = json!({
        "id": format!("chatcmpl-{}", response.request_id),
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {},
            "finish_reason": response.finish_reason,
        }],
        "prompt_cache_hit": response.prompt_cache_hit,
        "cached_tokens": response.cached_tokens,
        "prompt_cache_bytes": response.prompt_cache_bytes,
        "active_batch_cache_bytes": response.active_batch_cache_bytes,
        "prompt_batch_size": response.prompt_batch_size,
        "decode_batch_size": response.decode_batch_size,
        "image_count": response.image_count,
        "image_preprocess_latency_ms": response.image_preprocess_latency_ms,
        "prompt_template_latency_ms": response.prompt_template_latency_ms,
        "vision_feature_cache_hit": response.vision_feature_cache_hit,
        "vision_feature_cache_bytes": response.vision_feature_cache_bytes,
        "vision_feature_cache_entries": response.vision_feature_cache_entries,
        "vision_feature_cache_evictions": response.vision_feature_cache_evictions,
        "peak_memory_bytes": response.peak_memory_bytes,
        "image_width": response.image_width,
        "image_height": response.image_height,
    });
    write!(writer, "data: {}\n\n", done_event)?;
    if emit_usage {
        let usage_event = json!({
        "id": format!("chatcmpl-{}", response.request_id),
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [],
            "usage": {
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
                "total_tokens": response.prompt_tokens.saturating_add(response.completion_tokens),
                "prompt_tokens_details": {
                "cached_tokens": response.cached_tokens.unwrap_or(0),
                },
            },
        });
        write!(writer, "data: {}\n\n", usage_event)?;
    }
    write!(writer, "data: [DONE]\n\n")?;
    writer.flush()?;
    Ok(())
}

/// Renders the `delta` object of one streamed chunk.
fn chunk_delta(delta: &ChatCompletionDelta) -> Value {
    let mut payload = json!({"role": "assistant"});
    if let Some(reasoning) = &delta.reasoning {
        payload["reasoning_content"] = json!(reasoning);
    }
    if !delta.tool_calls.is_empty() {
        payload["tool_calls"] = json!(delta.tool_calls);
    }
    let text_only = delta.reasoning.is_none() && delta.tool_calls.is_empty();
    if text_only || !delta.delta.is_empty() {
        payload["content"] = json!(delta.delta);
    }
    payload
}

/// Rejects tool use in a request to the VLM, which has no tool support.
fn reject_vlm_tools(request: &ChatCompletionRequest) -> Result<(), GatewayError> {
    let uses_tools = request.tools.is_some()
        || request
            .messages
            .iter()
            .any(|message| message.role == MessageRole::Tool || !message.tool_calls.is_empty());
    if uses_tools {
        return Err(GatewayError::ToolsNotSupported(format!(
            "model '{}' does not support tool calling: tools are available only with text models",
            request.model
        )));
    }
    Ok(())
}

fn record_gateway_queue_wait(runtime: &RuntimeState, modality: &str, queue_time_ms: u64) {
    runtime.metrics.set_labeled_gauge(
        "mlx_latency_by_backend_ms",
        &[
            ("backend", "gateway"),
            ("modality", modality),
            ("kind", "gateway_queue"),
        ],
        queue_time_ms,
    );
}

fn ensure_sse_stream_started<W: Write>(
    writer: &mut W,
    stream_started: &mut bool,
) -> Result<(), GatewayError> {
    if *stream_started {
        return Ok(());
    }
    write!(
        writer,
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
    )?;
    *stream_started = true;
    Ok(())
}

fn gateway_error_response(err: &GatewayError) -> HttpResponse {
    match err {
        GatewayError::InvalidRequest(message) => {
            json_error_response("400 Bad Request", "INVALID_REQUEST", message)
        }
        GatewayError::ToolsNotSupported(message) => {
            json_error_response("400 Bad Request", "TOOLS_NOT_SUPPORTED", message)
        }
        GatewayError::WorkerStartup(message) => {
            json_error_response("503 Service Unavailable", "WORKER_UNAVAILABLE", message)
        }
        GatewayError::BenchmarkBusy(message) => {
            json_error_response("409 Conflict", "BENCHMARK_BUSY", message)
        }
        GatewayError::Protocol(message) => {
            json_error_response("500 Internal Server Error", "PROTOCOL_ERROR", message)
        }
        GatewayError::Io(err) => {
            json_error_response("500 Internal Server Error", "IO_ERROR", &err.to_string())
        }
    }
}

/// Watches for the client closing its connection while a request runs.
///
/// Dropping it closes the read side, which ends a blocked `peek` at once, so
/// the response does not wait for the poll interval. A connection carries one
/// request, so nothing is read from it afterwards.
struct DisconnectMonitor {
    stream: TcpStream,
    disconnected: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl DisconnectMonitor {
    fn start(stream: TcpStream) -> Result<Self, GatewayError> {
        stream.set_read_timeout(Some(Duration::from_millis(50)))?;
        let watched = stream.try_clone()?;
        let disconnected = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let watch_disconnected = disconnected.clone();
        let watch_stop = stop.clone();
        let handle = thread::spawn(move || {
            let mut probe = [0_u8; 1];
            while !watch_stop.load(Ordering::Relaxed) {
                match watched.peek(&mut probe) {
                    Ok(0) => {
                        let closed_by_client = !watch_stop.load(Ordering::Acquire);
                        watch_disconnected.store(closed_by_client, Ordering::Relaxed);
                        break;
                    }
                    Ok(_) => thread::park_timeout(Duration::from_millis(50)),
                    Err(err)
                        if matches!(
                            err.kind(),
                            std::io::ErrorKind::WouldBlock
                                | std::io::ErrorKind::TimedOut
                                | std::io::ErrorKind::Interrupted
                        ) => {}
                    Err(_) => {
                        watch_disconnected.store(true, Ordering::Relaxed);
                        break;
                    }
                }
            }
        });
        Ok(Self {
            stream,
            disconnected,
            stop,
            handle: Some(handle),
        })
    }

    fn disconnected(&self) -> Arc<AtomicBool> {
        self.disconnected.clone()
    }
}

impl Drop for DisconnectMonitor {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        let _ = self.stream.shutdown(std::net::Shutdown::Read);
        if let Some(handle) = self.handle.take() {
            handle.thread().unpark();
            let _ = handle.join();
        }
    }
}

struct DisconnectCancellation {
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl DisconnectCancellation {
    fn start(
        disconnected: Option<Arc<AtomicBool>>,
        backend: Arc<dyn ChatCompletionService>,
        request_id: String,
    ) -> Option<Self> {
        let disconnected = disconnected?;
        let stop = Arc::new(AtomicBool::new(false));
        let cancel_stop = stop.clone();
        let handle = thread::spawn(move || {
            while !cancel_stop.load(Ordering::Relaxed) {
                if disconnected.load(Ordering::Relaxed) {
                    let _ = backend.cancel(&request_id);
                    break;
                }
                thread::park_timeout(Duration::from_millis(10));
            }
        });
        Some(Self {
            stop,
            handle: Some(handle),
        })
    }
}

impl Drop for DisconnectCancellation {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            handle.thread().unpark();
            let _ = handle.join();
        }
    }
}

fn not_ready_response(status: &ModelStatus) -> HttpResponse {
    HttpResponse {
        status: "503 Service Unavailable".to_string(),
        content_type: "application/json",
        body: json!({
            "status": "not_ready",
            "ready": false,
            "reason": readiness_reason(status),
            "model": status.model,
            "state": status.state,
            "last_error": status.last_error,
        })
        .to_string(),
    }
}

fn not_ready_error(status: &ModelStatus) -> HttpResponse {
    let code = if status.state == ModelState::Failed {
        "MODEL_LOAD_FAILED"
    } else {
        "MODEL_NOT_READY"
    };
    let message = if status.state == ModelState::Failed {
        "model failed to load"
    } else {
        "model is not ready"
    };
    let mut payload = json!({
        "error": {
            "code": code,
            "type": error_type("503 Service Unavailable"),
            "message": message,
            "model": status.model,
            "state": status.state,
        }
    });

    if let Some(error) = &status.last_error {
        payload["error"]["last_error"] = json!(error);
    }

    HttpResponse {
        status: "503 Service Unavailable".to_string(),
        content_type: "application/json",
        body: payload.to_string(),
    }
}

fn readiness_reason(status: &ModelStatus) -> &'static str {
    match status.state {
        ModelState::NotLoaded => "model_not_loaded",
        ModelState::Downloading => "model_downloading",
        ModelState::Verifying => "model_verifying",
        ModelState::LoadingWeights => "model_loading",
        ModelState::InitializingRuntime => "runtime_initializing",
        ModelState::WarmingUp => "warmup_not_finished",
        ModelState::Ready => "ready",
        ModelState::Degraded => "model_degraded",
        ModelState::Failed => "model_load_failed",
        ModelState::Unloading => "model_unloading",
    }
}

fn json_error_response(status: &str, code: &str, message: &str) -> HttpResponse {
    HttpResponse {
        status: status.to_string(),
        content_type: "application/json",
        body: json!({
            "error": { "code": code, "type": error_type(status), "message": message }
        })
        .to_string(),
    }
}

fn error_type(status: &str) -> &'static str {
    if status.starts_with("429") {
        "rate_limit_error"
    } else if status.starts_with('4') {
        "invalid_request_error"
    } else {
        "server_error"
    }
}

fn internal_error_response(message: &str) -> HttpResponse {
    json_error_response("500 Internal Server Error", "INTERNAL_ERROR", message)
}

fn runtime_model_name(runtime: &RuntimeState) -> String {
    runtime
        .snapshot()
        .map(|status| status.model)
        .unwrap_or_else(|_| "unknown".to_string())
}

fn stream_completion_created() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};

    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn model_path_name(path: &str) -> Option<String> {
    let segments: Vec<&str> = path.trim_matches('/').split('/').collect();
    match segments.as_slice() {
        ["models", model, "status"] | ["models", model, "ready"] => percent_decode(model),
        _ => None,
    }
}

fn percent_decode(segment: &str) -> Option<String> {
    let mut bytes = Vec::with_capacity(segment.len());
    let mut index = 0;
    let raw = segment.as_bytes();

    while index < raw.len() {
        match raw[index] {
            b'%' if index + 2 < raw.len() => {
                let hex = &segment[index + 1..index + 3];
                let value = u8::from_str_radix(hex, 16).ok()?;
                bytes.push(value);
                index += 3;
            }
            value => {
                bytes.push(value);
                index += 1;
            }
        }
    }

    String::from_utf8(bytes).ok()
}

/// Track VLM lifecycle: mark VLM as failed after first failed request.
fn track_vlm_lifecycle_failure(runtime: &RuntimeState, err: &GatewayError) {
    if !matches!(err, GatewayError::InvalidRequest(_)) {
        if let Ok(vlm_status) = runtime.snapshot_vlm() {
            if vlm_status.state == ModelState::NotLoaded {
                let _ = runtime.mark_vlm_failed("VLM_LOAD_FAILED", err.to_string());
            }
        }
    }
}

fn not_found_response() -> HttpResponse {
    HttpResponse {
        status: "404 Not Found".to_string(),
        content_type: "text/plain; charset=utf-8",
        body: "not found".to_string(),
    }
}

fn write_response<W: Write>(
    stream: &mut W,
    status: &str,
    content_type: &str,
    body: impl AsRef<[u8]>,
) -> Result<(), GatewayError> {
    let body = body.as_ref();
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nContent-Type: {content_type}\r\nConnection: close\r\n\r\n",
        body.len()
    )?;
    stream.write_all(body)?;
    stream.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::GenerationConfig;
    use crate::supervisor::RuntimeState;
    use crate::telemetry::MetricsRegistry;
    use mlx_runtime_protocol::{
        ChatMessage, ContentPart, FunctionCall, ImageUrl, MessageContent, MessageRole,
        ModelLoadProgress, ModelState, ModelStatus, ToolCall, ToolCallDelta, ToolKind,
    };
    use std::io::Cursor;
    use std::net::TcpStream;
    use std::sync::atomic::AtomicBool;
    use std::sync::Mutex;

    #[test]
    fn live_endpoint_returns_200_even_when_not_ready() {
        assert_eq!(
            response_for_request(
                "GET /live HTTP/1.1\r\n",
                &[],
                &test_state(ModelState::LoadingWeights, Arc::new(FakeService::default()))
            )
            .status,
            "200 OK"
        );
    }

    #[test]
    fn version_endpoint_exposes_gateway_package_version() {
        let state = test_state(ModelState::NotLoaded, Arc::new(FakeService::default()));

        let response = response_for_request("GET /version HTTP/1.1\r\n", &[], &state);

        assert_eq!(response.status, "200 OK");
        assert!(response.body.contains(env!("CARGO_PKG_VERSION")));
    }

    #[test]
    fn benchmark_reset_is_hidden_when_process_is_not_enabled() {
        let state = test_state(ModelState::Ready, Arc::new(FakeService::default()));

        let response =
            response_for_request("POST /internal/benchmark/reset HTTP/1.1\r\n", b"{}", &state);

        assert_eq!(response.status, "404 Not Found");
    }

    #[test]
    fn benchmark_reset_rejects_active_gateway_work() {
        let state = benchmark_test_state();
        let Ok(_permit) = state.admission.acquire() else {
            panic!("test admission should be available");
        };

        let response =
            response_for_request("POST /internal/benchmark/reset HTTP/1.1\r\n", b"{}", &state);

        assert_eq!(response.status, "409 Conflict");
        assert!(response.body.contains("BENCHMARK_BUSY"));
    }

    #[test]
    fn benchmark_reset_returns_idle_cache_state_and_clears_counters() {
        let state = benchmark_test_state();
        state.runtime.metrics.increment_requests_total();

        let response = response_for_request(
            "POST /internal/benchmark/reset HTTP/1.1\r\n",
            br#"{"clear_cache":true,"reset_counters":true}"#,
            &state,
        );

        assert_eq!(response.status, "200 OK");
        assert!(response.body.contains("\"scheduler_idle\":true"));
        assert!(response.body.contains("\"graphs_preserved\":true"));
        assert!(state
            .runtime
            .metrics
            .render_prometheus(0)
            .contains("mlx_requests_total 0"));
    }

    #[test]
    fn ready_endpoint_returns_503_when_model_is_not_loaded() {
        assert_eq!(
            response_for_request(
                "GET /ready HTTP/1.1\r\n",
                &[],
                &test_state(ModelState::NotLoaded, Arc::new(FakeService::default()))
            )
            .status,
            "503 Service Unavailable"
        );
    }

    #[test]
    fn ready_endpoint_returns_200_when_model_is_ready() {
        let response = response_for_request(
            "GET /ready HTTP/1.1\r\n",
            &[],
            &test_state(ModelState::Ready, Arc::new(FakeService::default())),
        );
        assert_eq!(response.status, "200 OK");
        assert!(response.body.contains("\"ready\":true"));
    }

    #[test]
    fn ready_endpoint_returns_503_when_model_has_failed() {
        let runtime = test_runtime(ModelState::Failed);
        runtime
            .mark_failed("MODEL_LOAD_FAILED", "failed to load model weights")
            .unwrap();

        let response = response_for_request(
            "GET /ready HTTP/1.1\r\n",
            &[],
            &AppState {
                runtime,
                generation: GenerationConfig {
                    temperature: 0.7,
                    top_p: 0.9,
                    max_tokens: 32,
                },
                limits: crate::config::RequestLimits {
                    max_pending_requests: 64,
                    max_active_requests: 16,
                    max_prompt_tokens: 32_768,
                    max_completion_tokens: 4_096,
                    max_total_tokens_per_request: 65_536,
                    request_timeout_seconds: 300,
                    max_vlm_images: 5,
                    max_audio_bytes: crate::config::DEFAULT_MAX_AUDIO_BYTES,
                    max_chat_body_bytes: crate::config::DEFAULT_MAX_CHAT_BODY_BYTES,
                    allow_local_image_paths: false,
                },
                telemetry: crate::config::TelemetryConfig::default(),
                admission: Arc::new(RequestAdmission::new(64, 16, Duration::from_secs(300))),
                model: "test-model".to_string(),
                vlm_model: None,
                transcription_model: None,
                test_backend: Some(Arc::new(FakeService::default())),
            },
        );

        assert_eq!(response.status, "503 Service Unavailable");
        assert!(response.body.contains("\"MODEL_LOAD_FAILED\""));
    }

    #[test]
    fn models_endpoint_lists_the_configured_model() {
        let response = response_for_request(
            "GET /models HTTP/1.1\r\n",
            &[],
            &test_state(ModelState::Ready, Arc::new(FakeService::default())),
        );
        assert_eq!(response.status, "200 OK");
        assert!(response.body.contains("\"models\""));
        assert!(response.body.contains("\"test-model\""));
    }

    #[test]
    fn model_ready_endpoint_returns_200_for_ready_model() {
        let response = response_for_request(
            "GET /models/test-model/ready HTTP/1.1\r\n",
            &[],
            &test_state(ModelState::Ready, Arc::new(FakeService::default())),
        );
        assert_eq!(response.status, "200 OK");
        assert!(response.body.contains("\"ready\":true"));
    }

    #[test]
    fn startup_endpoint_reports_starting_state() {
        let response = response_for_request(
            "GET /startup HTTP/1.1\r\n",
            &[],
            &test_state(ModelState::LoadingWeights, Arc::new(FakeService::default())),
        );
        assert_eq!(response.status, "200 OK");
        assert!(response.body.contains("\"status\":\"starting\""));
        assert!(response.body.contains("\"loading_weights\""));
    }

    #[test]
    fn health_endpoint_remains_plain_text_healthy_when_ready() {
        let response = response_for_request(
            "GET /health HTTP/1.1\r\n",
            &[],
            &test_state(ModelState::Ready, Arc::new(FakeService::default())),
        );
        assert_eq!(response.status, "200 OK");
        assert_eq!(response.content_type, "text/plain; charset=utf-8");
        assert_eq!(response.body, "healthy");
    }

    #[test]
    fn health_endpoint_remains_plain_text_unhealthy_when_loading() {
        let response = response_for_request(
            "GET /health HTTP/1.1\r\n",
            &[],
            &test_state(ModelState::LoadingWeights, Arc::new(FakeService::default())),
        );
        assert_eq!(response.status, "503 Service Unavailable");
        assert_eq!(response.content_type, "text/plain; charset=utf-8");
        assert_eq!(response.body, "unhealthy");
    }

    #[test]
    fn metrics_endpoint_exposes_prometheus_metrics() {
        let service = Arc::new(FakeService {
            response: Mutex::new(Some(ChatCompletionResponse {
                request_id: "req-1".to_string(),
                model: "test-model".to_string(),
                text: "hello".to_string(),
                finish_reason: "stop".to_string(),
                prompt_tokens: 12,
                completion_tokens: 7,
                ..Default::default()
            })),
        });
        let state = test_state(ModelState::Ready, service);
        let body = serde_json::to_vec(&json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 16,
            "temperature": 0.0,
            "top_p": 1.0
        }))
        .unwrap();

        let response =
            response_for_request("POST /v1/chat/completions HTTP/1.1\r\n", &body, &state);
        assert_eq!(response.status, "200 OK");

        let metrics = response_for_request("GET /metrics HTTP/1.1\r\n", &[], &state);
        assert_eq!(metrics.status, "200 OK");
        assert_eq!(
            metrics.content_type,
            "text/plain; version=0.0.4; charset=utf-8"
        );
        assert!(metrics.body.contains("mlx_requests_total 1"));
        assert!(metrics.body.contains("mlx_requests_active 0"));
        assert!(metrics.body.contains("mlx_prompt_tokens_total 12"));
        assert!(metrics.body.contains("mlx_completion_tokens_total 7"));
        assert!(metrics.body.contains("mlx_worker_up 1"));
        assert!(metrics.body.contains("mlx_ttft_ms_bucket"));
    }

    #[test]
    fn metrics_disabled_when_prometheus_off() {
        let state = AppState {
            telemetry: crate::config::TelemetryConfig {
                enable_prometheus: false,
                ..Default::default()
            },
            ..test_state(ModelState::Ready, Arc::new(FakeService::default()))
        };
        let response = response_for_request("GET /metrics HTTP/1.1\r\n", &[], &state);
        assert_eq!(response.status, "404 Not Found");
    }

    #[test]
    fn metrics_served_on_custom_path() {
        let state = AppState {
            telemetry: crate::config::TelemetryConfig {
                enable_prometheus: true,
                metrics_path: "/custom-metrics".to_string(),
            },
            ..test_state(ModelState::Ready, Arc::new(FakeService::default()))
        };
        let ok = response_for_request("GET /custom-metrics HTTP/1.1\r\n", &[], &state);
        assert_eq!(ok.status, "200 OK");
        assert_eq!(ok.content_type, "text/plain; version=0.0.4; charset=utf-8");

        let not_found = response_for_request("GET /metrics HTTP/1.1\r\n", &[], &state);
        assert_eq!(not_found.status, "404 Not Found");
    }

    #[test]
    fn queue_rejected_counter_only_increments_on_429() {
        let metrics = Arc::new(MetricsRegistry::new());
        let body = serde_json::to_vec(&json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 16,
            "temperature": 0.0,
            "top_p": 1.0
        }))
        .unwrap();

        let runtime = RuntimeState::new_with_metrics("test-model", metrics.clone());
        let mut status = ModelStatus::new("test-model");
        status.set_state(ModelState::Ready);
        status.mark_ready(None, None, 0);
        runtime.set_status(status).unwrap();

        let state = AppState {
            runtime,
            admission: Arc::new(RequestAdmission::new(10, 10, Duration::from_secs(300))),
            generation: GenerationConfig {
                temperature: 0.7,
                top_p: 0.9,
                max_tokens: 32,
            },
            limits: crate::config::RequestLimits {
                max_pending_requests: 64,
                max_active_requests: 16,
                max_prompt_tokens: 32_768,
                max_completion_tokens: 4_096,
                max_total_tokens_per_request: 65_536,
                request_timeout_seconds: 300,
                max_vlm_images: 5,
                max_audio_bytes: crate::config::DEFAULT_MAX_AUDIO_BYTES,
                max_chat_body_bytes: crate::config::DEFAULT_MAX_CHAT_BODY_BYTES,
                allow_local_image_paths: false,
            },
            telemetry: crate::config::TelemetryConfig::default(),
            model: "test-model".to_string(),
            vlm_model: None,
            transcription_model: None,
            test_backend: Some(Arc::new(FakeService::default())),
        };

        let ok_response =
            response_for_request("POST /v1/chat/completions HTTP/1.1\r\n", &body, &state);
        assert_eq!(ok_response.status, "200 OK");

        let before_reject = metrics.render_prometheus(0);
        assert!(before_reject.contains("mlx_queue_rejected_total 0"));

        let rejected_state = AppState {
            admission: Arc::new(RequestAdmission::new(0, 0, Duration::from_secs(300))),
            ..state
        };
        let reject_response = response_for_request(
            "POST /v1/chat/completions HTTP/1.1\r\n",
            &body,
            &rejected_state,
        );
        assert_eq!(reject_response.status, "429 Too Many Requests");

        let after_reject = metrics.render_prometheus(0);
        assert!(after_reject.contains("mlx_queue_rejected_total 1"));
    }

    #[test]
    fn model_status_endpoint_returns_detailed_state() {
        let runtime = test_runtime(ModelState::LoadingWeights);
        runtime
            .set_status(ModelStatus {
                model: "test-model".to_string(),
                revision: Some("rev-1".to_string()),
                kind: Some(ModelKind::Chat),
                supports_images: false,
                state: ModelState::LoadingWeights,
                ready: false,
                servable: false,
                progress: Some(ModelLoadProgress {
                    downloaded_bytes: Some(8),
                    total_bytes: Some(16),
                    loaded_tensors: Some(1),
                    total_tensors: Some(2),
                    current_phase: Some("loading_weights".to_string()),
                }),
                device: Some("mps".to_string()),
                dtype: Some("float16".to_string()),
                loaded_at: None,
                started_loading_at: Some(1),
                last_transition_at: 2,
                last_error: None,
                warmup_passed: false,
                last_warmup_at: None,
                last_warmup_latency_ms: None,
            })
            .unwrap();

        let response = response_for_request(
            "GET /models/test-model/status HTTP/1.1\r\n",
            &[],
            &AppState {
                runtime,
                generation: GenerationConfig {
                    temperature: 0.7,
                    top_p: 0.9,
                    max_tokens: 32,
                },
                limits: crate::config::RequestLimits {
                    max_pending_requests: 64,
                    max_active_requests: 16,
                    max_prompt_tokens: 32_768,
                    max_completion_tokens: 4_096,
                    max_total_tokens_per_request: 65_536,
                    request_timeout_seconds: 300,
                    max_vlm_images: 5,
                    max_audio_bytes: crate::config::DEFAULT_MAX_AUDIO_BYTES,
                    max_chat_body_bytes: crate::config::DEFAULT_MAX_CHAT_BODY_BYTES,
                    allow_local_image_paths: false,
                },
                telemetry: crate::config::TelemetryConfig::default(),
                admission: Arc::new(RequestAdmission::new(64, 16, Duration::from_secs(300))),
                model: "test-model".to_string(),
                vlm_model: None,
                transcription_model: None,
                test_backend: Some(Arc::new(FakeService::default())),
            },
        );

        assert_eq!(response.status, "200 OK");
        assert!(response.body.contains("\"loading_weights\""));
        assert!(response.body.contains("\"loaded_tensors\":1"));
    }

    #[test]
    fn model_ready_endpoint_returns_404_for_unknown_model() {
        let response = response_for_request(
            "GET /models/other-model/ready HTTP/1.1\r\n",
            &[],
            &test_state(ModelState::Ready, Arc::new(FakeService::default())),
        );
        assert_eq!(response.status, "404 Not Found");
    }

    #[test]
    fn chat_completion_rejects_when_model_is_not_ready() {
        let body = serde_json::to_vec(&json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .unwrap();

        let response = response_for_request(
            "POST /v1/chat/completions HTTP/1.1\r\n",
            &body,
            &test_state(ModelState::LoadingWeights, Arc::new(FakeService::default())),
        );

        assert_eq!(response.status, "503 Service Unavailable");
        assert!(response.body.contains("\"MODEL_NOT_READY\""));
    }

    #[test]
    fn chat_completion_returns_429_when_queue_full() {
        let body = serde_json::to_vec(&json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .unwrap();
        let state = AppState {
            runtime: test_runtime(ModelState::Ready),
            generation: GenerationConfig {
                temperature: 0.7,
                top_p: 0.9,
                max_tokens: 32,
            },
            limits: crate::config::RequestLimits {
                max_pending_requests: 0,
                max_active_requests: 1,
                max_prompt_tokens: 32_768,
                max_completion_tokens: 4_096,
                max_total_tokens_per_request: 65_536,
                request_timeout_seconds: 300,
                max_vlm_images: 5,
                max_audio_bytes: crate::config::DEFAULT_MAX_AUDIO_BYTES,
                max_chat_body_bytes: crate::config::DEFAULT_MAX_CHAT_BODY_BYTES,
                allow_local_image_paths: false,
            },
            telemetry: crate::config::TelemetryConfig::default(),
            admission: Arc::new(RequestAdmission::new(0, 1, Duration::from_secs(300))),
            model: "test-model".to_string(),
            vlm_model: None,
            transcription_model: None,
            test_backend: Some(Arc::new(FakeService::default())),
        };
        let _permit = match state.admission.acquire() {
            Ok(permit) => permit,
            Err(response) => panic!("unexpected admission error: {}", response.status),
        };
        let response =
            response_for_request("POST /v1/chat/completions HTTP/1.1\r\n", &body, &state);

        assert_eq!(response.status, "429 Too Many Requests");
        assert!(response.body.contains("\"QUEUE_FULL\""));
    }

    #[test]
    fn chat_completion_returns_openai_style_response() {
        let service = Arc::new(FakeService {
            response: Mutex::new(Some(ChatCompletionResponse {
                request_id: "req-1".to_string(),
                model: "test-model".to_string(),
                text: "hello back".to_string(),
                finish_reason: "stop".to_string(),
                prompt_tokens: 10,
                completion_tokens: 3,
                ..Default::default()
            })),
        });
        let body = serde_json::to_vec(&json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 16,
            "temperature": 0.0,
            "top_p": 1.0
        }))
        .unwrap();

        let response = response_for_request(
            "POST /v1/chat/completions HTTP/1.1\r\n",
            &body,
            &test_state(ModelState::Ready, service),
        );

        assert_eq!(response.status, "200 OK");
        assert!(response.body.contains("\"chat.completion\""));
        assert!(response.body.contains("\"hello back\""));
    }

    #[test]
    fn streaming_chat_completion_writes_sse_chunks() {
        let service = Arc::new(StreamingService);
        let body = serde_json::to_vec(&json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 16,
            "temperature": 0.0,
            "top_p": 1.0,
            "stream": true
        }))
        .unwrap();
        let state = test_state(ModelState::Ready, service);
        let mut buffer = Cursor::new(Vec::new());

        stream_chat_completion_with_disconnect(&mut buffer, &body, &state, None).unwrap();

        let body = String::from_utf8(buffer.into_inner()).unwrap();
        assert!(body.contains("text/event-stream"));
        assert!(body.contains("chat.completion.chunk"));
        assert!(body.contains("data: [DONE]"));

        let header_end = "\r\n\r\n";
        let after_headers = body
            .find(header_end)
            .map(|pos| &body[pos + header_end.len()..])
            .unwrap_or("");
        assert!(
            after_headers.starts_with("data: "),
            "expected headers immediately followed by first data event, got: {:?}",
            after_headers.chars().take(30).collect::<String>()
        );

        let model_ref = "\"model\":\"test-model\"";
        let model_count = body.matches(model_ref).count();
        assert!(
            model_count >= 3,
            "expected at least 3 occurrences of consistent model field, got {}",
            model_count
        );
    }

    #[test]
    fn streaming_chat_completion_emits_usage_chunk_when_requested() {
        let service = Arc::new(StreamingService);
        let body = serde_json::to_vec(&json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 16,
            "temperature": 0.0,
            "top_p": 1.0,
            "stream": true,
            "stream_options": {"include_usage": true}
        }))
        .unwrap();
        let state = test_state(ModelState::Ready, service);
        let mut buffer = Cursor::new(Vec::new());

        stream_chat_completion_with_disconnect(&mut buffer, &body, &state, None).unwrap();

        let body = String::from_utf8(buffer.into_inner()).unwrap();
        assert!(body.contains("\"choices\":[]"));
        assert!(body.contains("\"usage\":{"));
        assert!(body.contains("\"prompt_tokens\":1"));
        assert!(body.contains("\"completion_tokens\":1"));
    }

    #[test]
    fn streaming_chat_completion_returns_http_400_before_stream_starts() {
        let service = Arc::new(InvalidStreamingService);
        let body = serde_json::to_vec(&json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 16,
            "temperature": 0.0,
            "top_p": 1.0,
            "stream": true
        }))
        .unwrap();
        let state = test_state(ModelState::Ready, service);
        let mut buffer = Cursor::new(Vec::new());

        stream_chat_completion_with_disconnect(&mut buffer, &body, &state, None).unwrap();

        let body = String::from_utf8(buffer.into_inner()).unwrap();
        assert!(body.starts_with("HTTP/1.1 400 Bad Request"));
        assert!(body.contains("\"INVALID_REQUEST\""));
        assert!(!body.contains("text/event-stream"));
    }

    #[test]
    fn streaming_chat_completion_cancels_when_disconnected_before_first_delta() {
        let service = Arc::new(CancellableStreamingService::default());
        let body = serde_json::to_vec(&json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 16,
            "temperature": 0.0,
            "top_p": 1.0,
            "stream": true
        }))
        .unwrap();
        let state = test_state(ModelState::Ready, service.clone());
        let mut buffer = Cursor::new(Vec::new());
        let disconnected = Arc::new(AtomicBool::new(false));
        let trigger = disconnected.clone();

        let flip = thread::spawn(move || {
            thread::sleep(Duration::from_millis(30));
            trigger.store(true, Ordering::Relaxed);
        });

        stream_chat_completion_with_disconnect(&mut buffer, &body, &state, Some(disconnected))
            .unwrap();
        flip.join().unwrap();

        assert_eq!(service.cancel_count(), 2);
        assert_eq!(String::from_utf8(buffer.into_inner()).unwrap(), "");
    }

    #[test]
    fn streaming_chat_completion_drains_worker_after_disconnect_during_stream() {
        let service = Arc::new(DelayedCancellableStreamingService::default());
        let body = serde_json::to_vec(&json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 16,
            "temperature": 0.0,
            "top_p": 1.0,
            "stream": true
        }))
        .unwrap();
        let state = test_state(ModelState::Ready, service.clone());
        let disconnected = Arc::new(AtomicBool::new(false));
        let mut writer = FailAfterFirstStreamChunk::default();

        stream_chat_completion_with_disconnect(
            &mut writer,
            &body,
            &state,
            Some(disconnected.clone()),
        )
        .unwrap();

        assert!(disconnected.load(Ordering::Relaxed));
        assert_eq!(service.cancel_count(), 1);
        assert!(!writer.buffer.is_empty());
    }

    fn test_state(state: ModelState, backend: Arc<dyn ChatCompletionService>) -> AppState {
        let runtime = test_runtime(state);
        AppState {
            runtime,
            generation: GenerationConfig {
                temperature: 0.7,
                top_p: 0.9,
                max_tokens: 32,
            },
            limits: crate::config::RequestLimits {
                max_pending_requests: 64,
                max_active_requests: 16,
                max_prompt_tokens: 32_768,
                max_completion_tokens: 4_096,
                max_total_tokens_per_request: 65_536,
                request_timeout_seconds: 300,
                max_vlm_images: 5,
                max_audio_bytes: crate::config::DEFAULT_MAX_AUDIO_BYTES,
                max_chat_body_bytes: crate::config::DEFAULT_MAX_CHAT_BODY_BYTES,
                allow_local_image_paths: false,
            },
            telemetry: crate::config::TelemetryConfig::default(),
            admission: Arc::new(RequestAdmission::new(64, 16, Duration::from_secs(300))),
            model: "test-model".to_string(),
            vlm_model: None,
            transcription_model: None,
            test_backend: Some(backend),
        }
    }

    fn benchmark_test_state() -> AppState {
        let state = test_state(ModelState::Ready, Arc::new(FakeService::default()));
        state.runtime.set_benchmark_enabled_for_test(true);
        state
    }

    fn test_runtime(state: ModelState) -> RuntimeState {
        let runtime = RuntimeState::new("test-model");
        let mut status = ModelStatus::new("test-model");
        status.set_state(state);
        runtime.set_status(status).unwrap();
        runtime
    }

    #[test]
    fn tcp_nodelay_is_set_on_accepted_stream() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let nodelay = stream.nodelay().unwrap();
            assert!(!nodelay, "default TcpStream should not have TCP_NODELAY");
            stream.set_nodelay(true).unwrap();
            assert!(stream.nodelay().unwrap(), "TCP_NODELAY should be set");
        });
        let client = TcpStream::connect(addr).unwrap();
        assert!(!client.nodelay().unwrap());
        drop(client);
        server.join().unwrap();
    }

    fn text_delta(text: &str) -> ChatCompletionDelta {
        ChatCompletionDelta {
            delta: text.to_string(),
            ..Default::default()
        }
    }

    #[derive(Default)]
    struct FakeService {
        response: Mutex<Option<ChatCompletionResponse>>,
    }

    impl ChatCompletionService for FakeService {
        fn complete(
            &self,
            _request: ChatCompletionRequest,
        ) -> Result<ChatCompletionResponse, GatewayError> {
            Ok(self
                .response
                .lock()
                .unwrap()
                .clone()
                .unwrap_or(ChatCompletionResponse {
                    request_id: "req-default".to_string(),
                    model: "test-model".to_string(),
                    text: "default".to_string(),
                    finish_reason: "stop".to_string(),
                    prompt_tokens: 1,
                    completion_tokens: 1,
                    ..Default::default()
                }))
        }

        fn stream(
            &self,
            request: ChatCompletionRequest,
            on_delta: &mut dyn FnMut(ChatCompletionDelta) -> Result<(), GatewayError>,
        ) -> Result<ChatCompletionResponse, GatewayError> {
            let response = self.complete(request.clone())?;
            on_delta(text_delta("hel"))?;
            on_delta(text_delta("lo"))?;
            Ok(ChatCompletionResponse {
                request_id: request.request_id,
                model: response.model,
                text: "hello".to_string(),
                finish_reason: response.finish_reason,
                prompt_tokens: response.prompt_tokens,
                completion_tokens: response.completion_tokens,
                ..Default::default()
            })
        }

        fn benchmark_reset(
            &self,
            _clear_cache: bool,
            _reset_counters: bool,
        ) -> Result<BenchmarkResetState, GatewayError> {
            Ok(BenchmarkResetState {
                request_id: "benchmark-reset-test".to_string(),
                scheduler_idle: true,
                cache_state: json!({"prefix_entries": 0}),
                model_preserved: true,
                graphs_preserved: true,
            })
        }
    }

    #[derive(Default)]
    struct StreamingService;

    impl ChatCompletionService for StreamingService {
        fn complete(
            &self,
            request: ChatCompletionRequest,
        ) -> Result<ChatCompletionResponse, GatewayError> {
            Ok(ChatCompletionResponse {
                request_id: request.request_id,
                model: request.model,
                text: "hello".to_string(),
                finish_reason: "stop".to_string(),
                prompt_tokens: 1,
                completion_tokens: 1,
                ..Default::default()
            })
        }

        fn stream(
            &self,
            request: ChatCompletionRequest,
            on_delta: &mut dyn FnMut(ChatCompletionDelta) -> Result<(), GatewayError>,
        ) -> Result<ChatCompletionResponse, GatewayError> {
            on_delta(text_delta("hel"))?;
            on_delta(text_delta("lo"))?;
            Ok(ChatCompletionResponse {
                request_id: request.request_id,
                model: request.model,
                text: "hello".to_string(),
                finish_reason: "stop".to_string(),
                prompt_tokens: 1,
                completion_tokens: 1,
                ..Default::default()
            })
        }
    }

    #[derive(Default)]
    struct InvalidStreamingService;

    impl ChatCompletionService for InvalidStreamingService {
        fn complete(
            &self,
            request: ChatCompletionRequest,
        ) -> Result<ChatCompletionResponse, GatewayError> {
            Ok(ChatCompletionResponse {
                request_id: request.request_id,
                model: request.model,
                text: "hello".to_string(),
                finish_reason: "stop".to_string(),
                prompt_tokens: 1,
                completion_tokens: 1,
                ..Default::default()
            })
        }

        fn stream(
            &self,
            _request: ChatCompletionRequest,
            _on_delta: &mut dyn FnMut(ChatCompletionDelta) -> Result<(), GatewayError>,
        ) -> Result<ChatCompletionResponse, GatewayError> {
            Err(GatewayError::InvalidRequest("prompt too long".to_string()))
        }
    }

    #[derive(Default, Clone)]
    struct CancellableStreamingService {
        cancelled: Arc<AtomicBool>,
        cancel_calls: Arc<Mutex<usize>>,
    }

    impl CancellableStreamingService {
        fn cancel_count(&self) -> usize {
            *self.cancel_calls.lock().unwrap()
        }
    }

    /// Service that fails on first `complete()` call, succeeds on subsequent.
    /// Used to test VLM lifecycle recovery from transient failure.
    #[derive(Default)]
    struct RecoveryService {
        attempts: Mutex<usize>,
    }

    impl ChatCompletionService for RecoveryService {
        fn complete(
            &self,
            request: ChatCompletionRequest,
        ) -> Result<ChatCompletionResponse, GatewayError> {
            let mut attempts = self.attempts.lock().unwrap();
            *attempts += 1;
            if *attempts == 1 {
                Err(GatewayError::Protocol("transient vlm error".to_string()))
            } else {
                Ok(ChatCompletionResponse {
                    request_id: request.request_id,
                    model: request.model,
                    text: "recovered".to_string(),
                    finish_reason: "stop".to_string(),
                    prompt_tokens: 1,
                    completion_tokens: 1,
                    ..Default::default()
                })
            }
        }
    }

    impl ChatCompletionService for CancellableStreamingService {
        fn complete(
            &self,
            request: ChatCompletionRequest,
        ) -> Result<ChatCompletionResponse, GatewayError> {
            Ok(ChatCompletionResponse {
                request_id: request.request_id,
                model: request.model,
                text: "hello".to_string(),
                finish_reason: "stop".to_string(),
                prompt_tokens: 1,
                completion_tokens: 1,
                ..Default::default()
            })
        }

        fn stream(
            &self,
            _request: ChatCompletionRequest,
            _on_delta: &mut dyn FnMut(ChatCompletionDelta) -> Result<(), GatewayError>,
        ) -> Result<ChatCompletionResponse, GatewayError> {
            while !self.cancelled.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(10));
            }
            Err(GatewayError::Protocol("cancelled".to_string()))
        }

        fn cancel(&self, _request_id: &str) -> Result<(), GatewayError> {
            self.cancelled.store(true, Ordering::Relaxed);
            *self.cancel_calls.lock().unwrap() += 1;
            Ok(())
        }
    }

    #[derive(Default, Clone)]
    struct DelayedCancellableStreamingService {
        cancelled: Arc<AtomicBool>,
        cancel_calls: Arc<Mutex<usize>>,
    }

    impl DelayedCancellableStreamingService {
        fn cancel_count(&self) -> usize {
            *self.cancel_calls.lock().unwrap()
        }
    }

    impl ChatCompletionService for DelayedCancellableStreamingService {
        fn complete(
            &self,
            request: ChatCompletionRequest,
        ) -> Result<ChatCompletionResponse, GatewayError> {
            Ok(ChatCompletionResponse {
                request_id: request.request_id,
                model: request.model,
                text: "hello".to_string(),
                finish_reason: "stop".to_string(),
                prompt_tokens: 1,
                completion_tokens: 1,
                ..Default::default()
            })
        }

        fn stream(
            &self,
            request: ChatCompletionRequest,
            on_delta: &mut dyn FnMut(ChatCompletionDelta) -> Result<(), GatewayError>,
        ) -> Result<ChatCompletionResponse, GatewayError> {
            on_delta(text_delta("A"))?;
            on_delta(text_delta("B"))?;
            while !self.cancelled.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(10));
            }
            Ok(ChatCompletionResponse {
                request_id: request.request_id,
                model: request.model,
                text: "A".to_string(),
                finish_reason: "cancelled".to_string(),
                prompt_tokens: 1,
                completion_tokens: 1,
                ..Default::default()
            })
        }

        fn cancel(&self, _request_id: &str) -> Result<(), GatewayError> {
            self.cancelled.store(true, Ordering::Relaxed);
            *self.cancel_calls.lock().unwrap() += 1;
            Ok(())
        }
    }

    #[derive(Default)]
    struct FailAfterFirstStreamChunk {
        buffer: Vec<u8>,
        writes: usize,
    }

    impl Write for FailAfterFirstStreamChunk {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.writes += 1;
            if self.writes >= 2 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "client disconnected",
                ));
            }
            self.buffer.extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn inspect_vlm_messages_detects_and_counts_image_parts() {
        let text_only = vec![ChatMessage::new(MessageRole::User, "hello")];
        assert_eq!(inspect_vlm_messages(&text_only), Ok((false, 0)));

        let image = |url: &str| ContentPart::ImageUrl {
            image_url: ImageUrl {
                url: url.to_string(),
                detail: None,
            },
        };
        let with_images = vec![ChatMessage::new(
            MessageRole::User,
            MessageContent::Parts(vec![
                ContentPart::Text {
                    text: "compare".to_string(),
                },
                image("https://example.com/a.jpg"),
                image("https://example.com/b.jpg"),
            ]),
        )];
        assert_eq!(inspect_vlm_messages(&with_images), Ok((true, 2)));
    }

    #[test]
    fn models_endpoint_lists_vlm_model_when_configured() {
        let runtime = RuntimeState::new("text-model");
        let mut status = ModelStatus::new("text-model");
        status.set_state(ModelState::Ready);
        runtime.set_status(status).unwrap();
        runtime.set_vlm_model("vlm-model".to_string());
        let _ = runtime.mark_vlm_ready(1);
        let state = AppState {
            runtime,
            generation: GenerationConfig {
                temperature: 0.7,
                top_p: 0.9,
                max_tokens: 32,
            },
            limits: crate::config::RequestLimits {
                max_pending_requests: 64,
                max_active_requests: 16,
                max_prompt_tokens: 32_768,
                max_completion_tokens: 4_096,
                max_total_tokens_per_request: 65_536,
                request_timeout_seconds: 300,
                max_vlm_images: 5,
                max_audio_bytes: crate::config::DEFAULT_MAX_AUDIO_BYTES,
                max_chat_body_bytes: crate::config::DEFAULT_MAX_CHAT_BODY_BYTES,
                allow_local_image_paths: false,
            },
            telemetry: crate::config::TelemetryConfig::default(),
            admission: Arc::new(RequestAdmission::new(64, 16, Duration::from_secs(300))),
            model: "text-model".to_string(),
            vlm_model: Some("vlm-model".to_string()),
            transcription_model: None,
            test_backend: Some(Arc::new(FakeService::default())),
        };
        let response = response_for_request("GET /models HTTP/1.1\r\n", &[], &state);
        assert_eq!(response.status, "200 OK");
        assert!(response.body.contains("\"text-model\""));
        assert!(response.body.contains("\"vlm-model\""));
    }

    #[test]
    fn models_endpoint_single_model_when_no_vlm_configured() {
        let state = test_state(ModelState::Ready, Arc::new(FakeService::default()));
        let response = response_for_request("GET /models HTTP/1.1\r\n", &[], &state);
        assert_eq!(response.status, "200 OK");
        assert!(response.body.contains("\"test-model\""));
        assert_eq!(response.body.matches("\"name\"").count(), 1);
    }

    #[test]
    fn vlm_model_status_endpoint_returns_200() {
        let runtime = RuntimeState::new("text-model");
        let mut status = ModelStatus::new("text-model");
        status.set_state(ModelState::Ready);
        runtime.set_status(status).unwrap();
        runtime.set_vlm_model("vlm-model".to_string());
        let _ = runtime.mark_vlm_ready(1);
        let state = AppState {
            runtime,
            generation: GenerationConfig {
                temperature: 0.7,
                top_p: 0.9,
                max_tokens: 32,
            },
            limits: crate::config::RequestLimits {
                max_pending_requests: 64,
                max_active_requests: 16,
                max_prompt_tokens: 32_768,
                max_completion_tokens: 4_096,
                max_total_tokens_per_request: 65_536,
                request_timeout_seconds: 300,
                max_vlm_images: 5,
                max_audio_bytes: crate::config::DEFAULT_MAX_AUDIO_BYTES,
                max_chat_body_bytes: crate::config::DEFAULT_MAX_CHAT_BODY_BYTES,
                allow_local_image_paths: false,
            },
            telemetry: crate::config::TelemetryConfig::default(),
            admission: Arc::new(RequestAdmission::new(64, 16, Duration::from_secs(300))),
            model: "text-model".to_string(),
            vlm_model: Some("vlm-model".to_string()),
            transcription_model: None,
            test_backend: Some(Arc::new(FakeService::default())),
        };
        let response =
            response_for_request("GET /models/vlm-model/status HTTP/1.1\r\n", &[], &state);
        assert_eq!(response.status, "200 OK");
        assert!(response.body.contains("\"vlm-model\""));
        assert!(response.body.contains("\"ready\":true"));
    }

    #[test]
    fn vlm_model_ready_endpoint_returns_200() {
        let runtime = RuntimeState::new("text-model");
        let mut status = ModelStatus::new("text-model");
        status.set_state(ModelState::Ready);
        runtime.set_status(status).unwrap();
        runtime.set_vlm_model("vlm-model".to_string());
        let _ = runtime.mark_vlm_ready(1);
        let state = AppState {
            runtime,
            generation: GenerationConfig {
                temperature: 0.7,
                top_p: 0.9,
                max_tokens: 32,
            },
            limits: crate::config::RequestLimits {
                max_pending_requests: 64,
                max_active_requests: 16,
                max_prompt_tokens: 32_768,
                max_completion_tokens: 4_096,
                max_total_tokens_per_request: 65_536,
                request_timeout_seconds: 300,
                max_vlm_images: 5,
                max_audio_bytes: crate::config::DEFAULT_MAX_AUDIO_BYTES,
                max_chat_body_bytes: crate::config::DEFAULT_MAX_CHAT_BODY_BYTES,
                allow_local_image_paths: false,
            },
            telemetry: crate::config::TelemetryConfig::default(),
            admission: Arc::new(RequestAdmission::new(64, 16, Duration::from_secs(300))),
            model: "text-model".to_string(),
            vlm_model: Some("vlm-model".to_string()),
            transcription_model: None,
            test_backend: Some(Arc::new(FakeService::default())),
        };
        let response =
            response_for_request("GET /models/vlm-model/ready HTTP/1.1\r\n", &[], &state);
        assert_eq!(response.status, "200 OK");
        assert!(response.body.contains("\"ready\":true"));
        assert!(response.body.contains("\"vlm-model\""));
    }

    #[test]
    fn vlm_model_not_ready_without_explicit_mark() {
        let runtime = RuntimeState::new("text-model");
        let mut status = ModelStatus::new("text-model");
        status.set_state(ModelState::Ready);
        runtime.set_status(status).unwrap();
        runtime.set_vlm_model("vlm-model".to_string());
        let state = AppState {
            runtime,
            generation: GenerationConfig {
                temperature: 0.7,
                top_p: 0.9,
                max_tokens: 32,
            },
            limits: crate::config::RequestLimits {
                max_pending_requests: 64,
                max_active_requests: 16,
                max_prompt_tokens: 32_768,
                max_completion_tokens: 4_096,
                max_total_tokens_per_request: 65_536,
                request_timeout_seconds: 300,
                max_vlm_images: 5,
                max_audio_bytes: crate::config::DEFAULT_MAX_AUDIO_BYTES,
                max_chat_body_bytes: crate::config::DEFAULT_MAX_CHAT_BODY_BYTES,
                allow_local_image_paths: false,
            },
            telemetry: crate::config::TelemetryConfig::default(),
            admission: Arc::new(RequestAdmission::new(64, 16, Duration::from_secs(300))),
            model: "text-model".to_string(),
            vlm_model: Some("vlm-model".to_string()),
            transcription_model: None,
            test_backend: Some(Arc::new(FakeService::default())),
        };
        let response =
            response_for_request("GET /models/vlm-model/ready HTTP/1.1\r\n", &[], &state);
        assert_eq!(response.status, "503 Service Unavailable");
        assert!(response.body.contains("\"ready\":false"));
        assert!(response.body.contains("\"not_loaded\""));
    }

    #[test]
    fn chat_completion_with_vlm_content_returns_200_when_vlm_configured() {
        let service = Arc::new(FakeService {
            response: Mutex::new(Some(ChatCompletionResponse {
                request_id: "req-vlm".to_string(),
                model: "vlm-model".to_string(),
                text: "VLM description".to_string(),
                finish_reason: "stop".to_string(),
                prompt_tokens: 15,
                completion_tokens: 8,
                ..Default::default()
            })),
        });
        let runtime = test_runtime(ModelState::Ready);
        runtime.set_vlm_model("vlm-model".to_string());
        let _ = runtime.mark_vlm_ready(1);
        let state = AppState {
            runtime,
            generation: GenerationConfig {
                temperature: 0.7,
                top_p: 0.9,
                max_tokens: 32,
            },
            limits: crate::config::RequestLimits {
                max_pending_requests: 64,
                max_active_requests: 16,
                max_prompt_tokens: 32_768,
                max_completion_tokens: 4_096,
                max_total_tokens_per_request: 65_536,
                request_timeout_seconds: 300,
                max_vlm_images: 5,
                max_audio_bytes: crate::config::DEFAULT_MAX_AUDIO_BYTES,
                max_chat_body_bytes: crate::config::DEFAULT_MAX_CHAT_BODY_BYTES,
                allow_local_image_paths: false,
            },
            telemetry: crate::config::TelemetryConfig::default(),
            admission: Arc::new(RequestAdmission::new(64, 16, Duration::from_secs(300))),
            model: "text-model".to_string(),
            vlm_model: Some("vlm-model".to_string()),
            transcription_model: None,
            test_backend: Some(service.clone()),
        };

        let body = serde_json::to_vec(&json!({
            "model": "vlm-model",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe this image"},
                        {"type": "image_url", "image_url": {"url": "https://example.com/img.png"}}
                    ]
                }
            ],
            "max_tokens": 32,
            "temperature": 0.0,
            "top_p": 1.0
        }))
        .unwrap();

        let response =
            response_for_request("POST /v1/chat/completions HTTP/1.1\r\n", &body, &state);
        assert_eq!(response.status, "200 OK");
        assert!(response.body.contains("\"chat.completion\""));
        assert!(response.body.contains("\"VLM description\""));
        assert!(response.body.contains("\"vlm-model\""));
    }

    #[test]
    fn chat_completion_with_vlm_content_rejected_when_no_vlm_configured() {
        let state = test_state(ModelState::Ready, Arc::new(FakeService::default()));

        let body = serde_json::to_vec(&json!({
            "model": "test-model",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe this image"},
                        {"type": "image_url", "image_url": {"url": "https://example.com/img.jpg"}}
                    ]
                }
            ],
            "max_tokens": 16
        }))
        .unwrap();

        let response =
            response_for_request("POST /v1/chat/completions HTTP/1.1\r\n", &body, &state);
        assert_eq!(response.status, "400 Bad Request");
        assert!(response.body.contains("\"VLM_NOT_CONFIGURED\""));
        assert!(response
            .body
            .contains("image content requires a VLM-capable model"));
    }

    #[test]
    fn streaming_chat_completion_with_vlm_content_works() {
        let service = Arc::new(StreamingService);
        let runtime = test_runtime(ModelState::Ready);
        runtime.set_vlm_model("vlm-model".to_string());
        let _ = runtime.mark_vlm_ready(1);
        let state = AppState {
            runtime,
            generation: GenerationConfig {
                temperature: 0.7,
                top_p: 0.9,
                max_tokens: 32,
            },
            limits: crate::config::RequestLimits {
                max_pending_requests: 64,
                max_active_requests: 16,
                max_prompt_tokens: 32_768,
                max_completion_tokens: 4_096,
                max_total_tokens_per_request: 65_536,
                request_timeout_seconds: 300,
                max_vlm_images: 5,
                max_audio_bytes: crate::config::DEFAULT_MAX_AUDIO_BYTES,
                max_chat_body_bytes: crate::config::DEFAULT_MAX_CHAT_BODY_BYTES,
                allow_local_image_paths: false,
            },
            telemetry: crate::config::TelemetryConfig::default(),
            admission: Arc::new(RequestAdmission::new(64, 16, Duration::from_secs(300))),
            model: "text-model".to_string(),
            vlm_model: Some("vlm-model".to_string()),
            transcription_model: None,
            test_backend: Some(service.clone()),
        };

        let body = serde_json::to_vec(&json!({
            "model": "vlm-model",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "what's in this image"},
                        {"type": "image_url", "image_url": {"url": "https://example.com/test.jpg"}}
                    ]
                }
            ],
            "max_tokens": 16,
            "temperature": 0.0,
            "top_p": 1.0,
            "stream": true
        }))
        .unwrap();

        let mut buffer = Cursor::new(Vec::new());
        stream_chat_completion_with_disconnect(&mut buffer, &body, &state, None).unwrap();

        let output = String::from_utf8(buffer.into_inner()).unwrap();
        assert!(output.contains("text/event-stream"));
        assert!(output.contains("chat.completion.chunk"));
        assert!(output.contains("data: [DONE]"));
    }

    #[test]
    fn chat_completion_text_only_to_vlm_model_succeeds() {
        let service = Arc::new(FakeService {
            response: Mutex::new(Some(ChatCompletionResponse {
                request_id: "req-vlm-text".to_string(),
                model: "vlm-model".to_string(),
                text: "VLM text response".to_string(),
                finish_reason: "stop".to_string(),
                prompt_tokens: 5,
                completion_tokens: 3,
                ..Default::default()
            })),
        });
        let runtime = test_runtime(ModelState::Ready);
        runtime.set_vlm_model("vlm-model".to_string());
        let _ = runtime.mark_vlm_ready(1);
        let state = AppState {
            runtime,
            generation: GenerationConfig {
                temperature: 0.7,
                top_p: 0.9,
                max_tokens: 32,
            },
            limits: crate::config::RequestLimits {
                max_pending_requests: 64,
                max_active_requests: 16,
                max_prompt_tokens: 32_768,
                max_completion_tokens: 4_096,
                max_total_tokens_per_request: 65_536,
                request_timeout_seconds: 300,
                max_vlm_images: 5,
                max_audio_bytes: crate::config::DEFAULT_MAX_AUDIO_BYTES,
                max_chat_body_bytes: crate::config::DEFAULT_MAX_CHAT_BODY_BYTES,
                allow_local_image_paths: false,
            },
            telemetry: crate::config::TelemetryConfig::default(),
            admission: Arc::new(RequestAdmission::new(64, 16, Duration::from_secs(300))),
            model: "text-model".to_string(),
            vlm_model: Some("vlm-model".to_string()),
            transcription_model: None,
            test_backend: Some(service.clone()),
        };

        let body = serde_json::to_vec(&json!({
            "model": "vlm-model",
            "messages": [{"role": "user", "content": "hello from text-only"}],
            "max_tokens": 16,
            "temperature": 0.0,
            "top_p": 1.0
        }))
        .unwrap();

        let response =
            response_for_request("POST /v1/chat/completions HTTP/1.1\r\n", &body, &state);
        assert_eq!(response.status, "200 OK");
        assert!(response.body.contains("\"VLM text response\""));
        assert!(response.body.contains("\"vlm-model\""));
    }

    /// Helper: creates a state with VLM configured and ready.
    fn vlm_ready_state(vlm_model: &str) -> AppState {
        let service = Arc::new(FakeService::default());
        let runtime = test_runtime(ModelState::Ready);
        runtime.set_vlm_model(vlm_model.to_string());
        let _ = runtime.mark_vlm_ready(1);
        AppState {
            runtime,
            generation: GenerationConfig {
                temperature: 0.7,
                top_p: 0.9,
                max_tokens: 32,
            },
            limits: crate::config::RequestLimits {
                max_pending_requests: 64,
                max_active_requests: 16,
                max_prompt_tokens: 32_768,
                max_completion_tokens: 4_096,
                max_total_tokens_per_request: 65_536,
                request_timeout_seconds: 300,
                max_vlm_images: 5,
                max_audio_bytes: crate::config::DEFAULT_MAX_AUDIO_BYTES,
                max_chat_body_bytes: crate::config::DEFAULT_MAX_CHAT_BODY_BYTES,
                allow_local_image_paths: false,
            },
            telemetry: crate::config::TelemetryConfig::default(),
            admission: Arc::new(RequestAdmission::new(64, 16, Duration::from_secs(300))),
            model: "text-model".to_string(),
            vlm_model: Some(vlm_model.to_string()),
            transcription_model: None,
            test_backend: Some(service),
        }
    }

    #[test]
    fn validate_image_urls_rejects_data_uri() {
        let result = inspect_vlm_messages(&[ChatMessage::new(
            MessageRole::User,
            MessageContent::Parts(vec![ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: "data:image/png;base64,abc123".to_string(),
                    detail: None,
                },
            }]),
        )]);
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(err.contains("unsupported image URL scheme"));
        assert!(err.contains("must be one of"));
    }

    #[test]
    fn validate_image_urls_accepts_loopback_http_scheme() {
        let result = inspect_vlm_messages(&[ChatMessage::new(
            MessageRole::User,
            MessageContent::Parts(vec![ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: "http://127.0.0.1:8000/img.jpg".to_string(),
                    detail: None,
                },
            }]),
        )]);
        assert!(result.is_ok());
    }

    #[test]
    fn validate_image_urls_accepts_ipv6_loopback_http_scheme() {
        let result = inspect_vlm_messages(&[ChatMessage::new(
            MessageRole::User,
            MessageContent::Parts(vec![ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: "http://[::1]:8000/img.jpg".to_string(),
                    detail: None,
                },
            }]),
        )]);
        assert!(result.is_ok());
    }

    #[test]
    fn validate_image_urls_rejects_remote_http_scheme() {
        let result = inspect_vlm_messages(&[ChatMessage::new(
            MessageRole::User,
            MessageContent::Parts(vec![ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: "http://example.com/img.jpg".to_string(),
                    detail: None,
                },
            }]),
        )]);
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(err.contains("localhost, 127.0.0.1, or ::1"));
    }

    #[test]
    fn validate_image_urls_accepts_local_path() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("vlm_local_{unique}.ppm"));
        std::fs::write(&path, "P3\n1 1\n255\n255 0 0\n").unwrap();
        let result = inspect_vlm_messages(&[ChatMessage::new(
            MessageRole::User,
            MessageContent::Parts(vec![ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: path.to_string_lossy().into_owned(),
                    detail: None,
                },
            }]),
        )]);
        assert!(result.is_ok());
    }

    #[test]
    fn validate_image_urls_rejects_long_url() {
        let long_url = "https://example.com/".to_string() + &"x".repeat(4096);
        let result = inspect_vlm_messages(&[ChatMessage::new(
            MessageRole::User,
            MessageContent::Parts(vec![ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: long_url,
                    detail: None,
                },
            }]),
        )]);
        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .contains("exceeds maximum length of 4096"));
    }

    #[test]
    fn validate_image_urls_accepts_https_scheme() {
        let result = inspect_vlm_messages(&[ChatMessage::new(
            MessageRole::User,
            MessageContent::Parts(vec![ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: "https://example.com/img.jpg".to_string(),
                    detail: None,
                },
            }]),
        )]);
        assert!(result.is_ok());
    }

    #[test]
    fn validate_image_urls_accepts_text_only() {
        let result = inspect_vlm_messages(&[ChatMessage::new(MessageRole::User, "just text")]);
        assert!(result.is_ok());
    }

    #[test]
    fn chat_completion_rejects_data_uri_image_url() {
        let state = vlm_ready_state("vlm-model");
        let body = serde_json::to_vec(&json!({
            "model": "vlm-model",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}}
                    ]
                }
            ],
            "max_tokens": 16
        }))
        .unwrap();

        let response =
            response_for_request("POST /v1/chat/completions HTTP/1.1\r\n", &body, &state);
        assert_eq!(response.status, "400 Bad Request");
        assert!(response.body.contains("\"INVALID_IMAGE_URL\""));
        assert!(response.body.contains("unsupported image URL scheme"));
    }

    #[test]
    fn chat_completion_rejects_remote_http_image_url() {
        let state = vlm_ready_state("vlm-model");
        let body = serde_json::to_vec(&json!({
            "model": "vlm-model",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe"},
                        {"type": "image_url", "image_url": {"url": "http://example.com/img.jpg"}}
                    ]
                }
            ],
            "max_tokens": 16
        }))
        .unwrap();

        let response =
            response_for_request("POST /v1/chat/completions HTTP/1.1\r\n", &body, &state);
        assert_eq!(response.status, "400 Bad Request");
        assert!(response.body.contains("\"INVALID_IMAGE_URL\""));
        assert!(response.body.contains("http"));
    }

    #[test]
    fn chat_completion_rejects_file_image_url() {
        let state = vlm_ready_state("vlm-model");
        let body = serde_json::to_vec(&json!({
            "model": "vlm-model",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe"},
                        {"type": "image_url", "image_url": {"url": "file:///tmp/img.jpg"}}
                    ]
                }
            ],
            "max_tokens": 16
        }))
        .unwrap();

        let response =
            response_for_request("POST /v1/chat/completions HTTP/1.1\r\n", &body, &state);
        assert_eq!(response.status, "400 Bad Request");
        assert!(response.body.contains("\"INVALID_IMAGE_URL\""));
        assert!(response.body.contains("file"));
    }

    #[test]
    fn chat_completion_accepts_https_image_url() {
        let service = Arc::new(FakeService {
            response: Mutex::new(Some(ChatCompletionResponse {
                request_id: "req-https".to_string(),
                model: "vlm-model".to_string(),
                text: "valid https image".to_string(),
                finish_reason: "stop".to_string(),
                prompt_tokens: 10,
                completion_tokens: 3,
                ..Default::default()
            })),
        });
        let runtime = test_runtime(ModelState::Ready);
        runtime.set_vlm_model("vlm-model".to_string());
        let _ = runtime.mark_vlm_ready(1);
        let state = AppState {
            runtime,
            generation: GenerationConfig {
                temperature: 0.7,
                top_p: 0.9,
                max_tokens: 32,
            },
            limits: crate::config::RequestLimits {
                max_pending_requests: 64,
                max_active_requests: 16,
                max_prompt_tokens: 32_768,
                max_completion_tokens: 4_096,
                max_total_tokens_per_request: 65_536,
                request_timeout_seconds: 300,
                max_vlm_images: 5,
                max_audio_bytes: crate::config::DEFAULT_MAX_AUDIO_BYTES,
                max_chat_body_bytes: crate::config::DEFAULT_MAX_CHAT_BODY_BYTES,
                allow_local_image_paths: false,
            },
            telemetry: crate::config::TelemetryConfig::default(),
            admission: Arc::new(RequestAdmission::new(64, 16, Duration::from_secs(300))),
            model: "text-model".to_string(),
            vlm_model: Some("vlm-model".to_string()),
            transcription_model: None,
            test_backend: Some(service),
        };

        let body = serde_json::to_vec(&json!({
            "model": "vlm-model",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe"},
                        {"type": "image_url", "image_url": {"url": "https://example.com/img.jpg"}}
                    ]
                }
            ],
            "max_tokens": 16
        }))
        .unwrap();

        let response =
            response_for_request("POST /v1/chat/completions HTTP/1.1\r\n", &body, &state);
        assert_eq!(response.status, "200 OK");
        assert!(response.body.contains("\"valid https image\""));
    }

    #[test]
    fn streaming_chat_completion_rejects_unsupported_image_url() {
        let state = vlm_ready_state("vlm-model");
        let body = serde_json::to_vec(&json!({
            "model": "vlm-model",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,xyz"}}
                    ]
                }
            ],
            "max_tokens": 16,
            "stream": true
        }))
        .unwrap();

        let mut buffer = Cursor::new(Vec::new());
        stream_chat_completion_with_disconnect(&mut buffer, &body, &state, None).unwrap();

        let output = String::from_utf8(buffer.into_inner()).unwrap();
        assert!(output.starts_with("HTTP/1.1 400 Bad Request"));
        assert!(output.contains("\"INVALID_IMAGE_URL\""));
        assert!(output.contains("unsupported image URL scheme"));
        assert!(!output.contains("text/event-stream"));
    }

    #[test]
    fn vlm_lifecycle_recovers_from_transient_failure() {
        let runtime = RuntimeState::new("text-model");
        let mut status = ModelStatus::new("text-model");
        status.set_state(ModelState::Ready);
        runtime.set_status(status).unwrap();
        runtime.set_vlm_model("vlm-model".to_string());

        let vlm_status = runtime.snapshot_vlm().unwrap();
        assert_eq!(vlm_status.state, ModelState::NotLoaded);
        assert!(!vlm_status.ready);

        track_vlm_lifecycle_failure(
            &runtime,
            &GatewayError::Protocol("transient vlm error".to_string()),
        );
        let vlm_status = runtime.snapshot_vlm().unwrap();
        assert_eq!(vlm_status.state, ModelState::Failed);
        assert!(!vlm_status.ready);

        runtime.mark_vlm_ready(7).unwrap();
        let vlm_status = runtime.snapshot_vlm().unwrap();
        assert_eq!(vlm_status.state, ModelState::Ready);
        assert!(vlm_status.ready);
        assert_eq!(vlm_status.last_warmup_latency_ms, Some(7));
    }

    #[test]
    fn vlm_lifecycle_invalid_request_does_not_mark_failed() {
        let runtime = RuntimeState::new("text-model");
        let mut status = ModelStatus::new("text-model");
        status.set_state(ModelState::Ready);
        runtime.set_status(status).unwrap();
        runtime.set_vlm_model("vlm-model".to_string());

        track_vlm_lifecycle_failure(
            &runtime,
            &GatewayError::InvalidRequest("bad prompt".to_string()),
        );
        let vlm_status = runtime.snapshot_vlm().unwrap();
        assert_eq!(
            vlm_status.state,
            ModelState::NotLoaded,
            "InvalidRequest errors must not mark VLM as failed"
        );
    }

    #[test]
    fn vlm_lifecycle_already_ready_stays_ready_on_success() {
        let runtime = RuntimeState::new("text-model");
        let mut status = ModelStatus::new("text-model");
        status.set_state(ModelState::Ready);
        runtime.set_status(status).unwrap();
        runtime.set_vlm_model("vlm-model".to_string());
        let _ = runtime.mark_vlm_ready(1);

        runtime.mark_vlm_ready(3).unwrap();
        let vlm_status = runtime.snapshot_vlm().unwrap();
        assert_eq!(vlm_status.state, ModelState::Ready);
        assert!(vlm_status.ready);
        assert_eq!(vlm_status.last_warmup_latency_ms, Some(3));
    }

    #[test]
    fn vlm_lifecycle_already_failed_stays_failed_on_failure() {
        let runtime = RuntimeState::new("text-model");
        let mut status = ModelStatus::new("text-model");
        status.set_state(ModelState::Ready);
        runtime.set_status(status).unwrap();
        runtime.set_vlm_model("vlm-model".to_string());
        let _ = runtime.mark_vlm_failed("VLM_LOAD_FAILED", "first failure");

        track_vlm_lifecycle_failure(
            &runtime,
            &GatewayError::Protocol("another failure".to_string()),
        );
        let vlm_status = runtime.snapshot_vlm().unwrap();
        assert_eq!(vlm_status.state, ModelState::Failed);
        assert!(!vlm_status.ready);
        assert_eq!(
            vlm_status.last_error.as_ref().map(|e| e.message.as_str()),
            Some("first failure")
        );
    }

    #[test]
    fn vlm_lifecycle_full_http_recovery_from_transient_failure() {
        let runtime = RuntimeState::new("text-model");
        let mut status = ModelStatus::new("text-model");
        status.set_state(ModelState::Ready);
        runtime.set_status(status).unwrap();
        runtime.set_vlm_model("vlm-model".to_string());
        runtime.mark_vlm_ready(9).unwrap();

        let service = Arc::new(RecoveryService::default());

        let state = AppState {
            runtime: runtime.clone(),
            generation: GenerationConfig {
                temperature: 0.7,
                top_p: 0.9,
                max_tokens: 32,
            },
            limits: crate::config::RequestLimits {
                max_pending_requests: 64,
                max_active_requests: 16,
                max_prompt_tokens: 32_768,
                max_completion_tokens: 4_096,
                max_total_tokens_per_request: 65_536,
                request_timeout_seconds: 300,
                max_vlm_images: 5,
                max_audio_bytes: crate::config::DEFAULT_MAX_AUDIO_BYTES,
                max_chat_body_bytes: crate::config::DEFAULT_MAX_CHAT_BODY_BYTES,
                allow_local_image_paths: false,
            },
            telemetry: crate::config::TelemetryConfig::default(),
            admission: Arc::new(RequestAdmission::new(64, 16, Duration::from_secs(300))),
            model: "text-model".to_string(),
            vlm_model: Some("vlm-model".to_string()),
            transcription_model: None,
            test_backend: Some(service.clone()),
        };

        let body = serde_json::to_vec(&json!({
            "model": "vlm-model",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe"},
                        {"type": "image_url", "image_url": {"url": "https://example.com/img.png"}}
                    ]
                }
            ],
            "max_tokens": 32,
            "temperature": 0.0,
            "top_p": 1.0
        }))
        .unwrap();

        let response =
            response_for_request("POST /v1/chat/completions HTTP/1.1\r\n", &body, &state);
        assert!(
            response.status.starts_with("5"),
            "first VLM request should return 5xx, got: {}",
            response.status
        );
        let vlm_status = runtime.snapshot_vlm().unwrap();
        assert_eq!(vlm_status.state, ModelState::Ready);

        let response =
            response_for_request("POST /v1/chat/completions HTTP/1.1\r\n", &body, &state);
        assert_eq!(response.status, "200 OK");
        assert!(response.body.contains("\"chat.completion\""));
        assert!(response.body.contains("\"recovered\""));

        let vlm_status = runtime.snapshot_vlm().unwrap();
        assert_eq!(vlm_status.state, ModelState::Ready);
        assert!(vlm_status.ready);
        assert_eq!(vlm_status.last_warmup_latency_ms, Some(9));
    }

    #[test]
    fn chat_completion_with_images_to_text_model_rejected_when_vlm_configured() {
        let service = Arc::new(FakeService::default());
        let runtime = test_runtime(ModelState::Ready);
        runtime.set_vlm_model("vlm-model".to_string());
        let _ = runtime.mark_vlm_ready(1);
        let state = AppState {
            runtime,
            generation: GenerationConfig {
                temperature: 0.7,
                top_p: 0.9,
                max_tokens: 32,
            },
            limits: crate::config::RequestLimits {
                max_pending_requests: 64,
                max_active_requests: 16,
                max_prompt_tokens: 32_768,
                max_completion_tokens: 4_096,
                max_total_tokens_per_request: 65_536,
                request_timeout_seconds: 300,
                max_vlm_images: 5,
                max_audio_bytes: crate::config::DEFAULT_MAX_AUDIO_BYTES,
                max_chat_body_bytes: crate::config::DEFAULT_MAX_CHAT_BODY_BYTES,
                allow_local_image_paths: false,
            },
            telemetry: crate::config::TelemetryConfig::default(),
            admission: Arc::new(RequestAdmission::new(64, 16, Duration::from_secs(300))),
            model: "text-model".to_string(),
            vlm_model: Some("vlm-model".to_string()),
            transcription_model: None,
            test_backend: Some(service.clone()),
        };

        let body = serde_json::to_vec(&json!({
            "model": "text-model",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe"},
                        {"type": "image_url", "image_url": {"url": "https://example.com/img.jpg"}}
                    ]
                }
            ],
            "max_tokens": 16
        }))
        .unwrap();

        let response =
            response_for_request("POST /v1/chat/completions HTTP/1.1\r\n", &body, &state);
        assert_eq!(response.status, "400 Bad Request");
        assert!(response.body.contains("\"VLM_NOT_CONFIGURED\""));
        assert!(response.body.contains("requested model is not VLM"));
    }

    #[test]
    fn vlm_non_streaming_rejects_too_many_images() {
        let runtime = test_runtime(ModelState::Ready);
        runtime.set_vlm_model("vlm-model".to_string());
        let _ = runtime.mark_vlm_ready(1);
        let state = AppState {
            runtime,
            generation: GenerationConfig {
                temperature: 0.7,
                top_p: 0.9,
                max_tokens: 32,
            },
            limits: crate::config::RequestLimits {
                max_pending_requests: 64,
                max_active_requests: 16,
                max_prompt_tokens: 32_768,
                max_completion_tokens: 4_096,
                max_total_tokens_per_request: 65_536,
                request_timeout_seconds: 300,
                max_vlm_images: 3,
                max_audio_bytes: crate::config::DEFAULT_MAX_AUDIO_BYTES,
                max_chat_body_bytes: crate::config::DEFAULT_MAX_CHAT_BODY_BYTES,
                allow_local_image_paths: false,
            },
            telemetry: crate::config::TelemetryConfig::default(),
            admission: Arc::new(RequestAdmission::new(64, 16, Duration::from_secs(300))),
            model: "text-model".to_string(),
            vlm_model: Some("vlm-model".to_string()),
            transcription_model: None,
            test_backend: Some(Arc::new(FakeService::default())),
        };

        let body = serde_json::to_vec(&json!({
            "model": "vlm-model",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe"},
                        {"type": "image_url", "image_url": {"url": "https://a.com/1.jpg"}},
                        {"type": "image_url", "image_url": {"url": "https://a.com/2.jpg"}},
                        {"type": "image_url", "image_url": {"url": "https://a.com/3.jpg"}},
                        {"type": "image_url", "image_url": {"url": "https://a.com/4.jpg"}}
                    ]
                }
            ],
            "max_tokens": 16
        }))
        .unwrap();

        let response =
            response_for_request("POST /v1/chat/completions HTTP/1.1\r\n", &body, &state);
        assert_eq!(response.status, "400 Bad Request");
        assert!(response.body.contains("\"TOO_MANY_IMAGES\""));
        assert!(response.body.contains("4 images, maximum allowed is 3"));
    }

    #[test]
    fn vlm_non_streaming_accepts_max_images() {
        let runtime = test_runtime(ModelState::Ready);
        runtime.set_vlm_model("vlm-model".to_string());
        let _ = runtime.mark_vlm_ready(1);
        let service = Arc::new(FakeService {
            response: Mutex::new(Some(ChatCompletionResponse {
                request_id: "req-max-img".to_string(),
                model: "vlm-model".to_string(),
                text: "described many images".to_string(),
                finish_reason: "stop".to_string(),
                prompt_tokens: 20,
                completion_tokens: 5,
                ..Default::default()
            })),
        });
        let state = AppState {
            runtime,
            generation: GenerationConfig {
                temperature: 0.7,
                top_p: 0.9,
                max_tokens: 32,
            },
            limits: crate::config::RequestLimits {
                max_pending_requests: 64,
                max_active_requests: 16,
                max_prompt_tokens: 32_768,
                max_completion_tokens: 4_096,
                max_total_tokens_per_request: 65_536,
                request_timeout_seconds: 300,
                max_vlm_images: 3,
                max_audio_bytes: crate::config::DEFAULT_MAX_AUDIO_BYTES,
                max_chat_body_bytes: crate::config::DEFAULT_MAX_CHAT_BODY_BYTES,
                allow_local_image_paths: false,
            },
            telemetry: crate::config::TelemetryConfig::default(),
            admission: Arc::new(RequestAdmission::new(64, 16, Duration::from_secs(300))),
            model: "text-model".to_string(),
            vlm_model: Some("vlm-model".to_string()),
            transcription_model: None,
            test_backend: Some(service),
        };

        let body = serde_json::to_vec(&json!({
            "model": "vlm-model",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe"},
                        {"type": "image_url", "image_url": {"url": "https://a.com/1.jpg"}},
                        {"type": "image_url", "image_url": {"url": "https://a.com/2.jpg"}},
                        {"type": "image_url", "image_url": {"url": "https://a.com/3.jpg"}}
                    ]
                }
            ],
            "max_tokens": 16
        }))
        .unwrap();

        let response =
            response_for_request("POST /v1/chat/completions HTTP/1.1\r\n", &body, &state);
        assert_eq!(response.status, "200 OK");
        assert!(response.body.contains("\"described many images\""));
    }

    #[test]
    fn vlm_streaming_rejects_too_many_images() {
        let runtime = test_runtime(ModelState::Ready);
        runtime.set_vlm_model("vlm-model".to_string());
        let _ = runtime.mark_vlm_ready(1);
        let state = AppState {
            runtime,
            generation: GenerationConfig {
                temperature: 0.7,
                top_p: 0.9,
                max_tokens: 32,
            },
            limits: crate::config::RequestLimits {
                max_pending_requests: 64,
                max_active_requests: 16,
                max_prompt_tokens: 32_768,
                max_completion_tokens: 4_096,
                max_total_tokens_per_request: 65_536,
                request_timeout_seconds: 300,
                max_vlm_images: 2,
                max_audio_bytes: crate::config::DEFAULT_MAX_AUDIO_BYTES,
                max_chat_body_bytes: crate::config::DEFAULT_MAX_CHAT_BODY_BYTES,
                allow_local_image_paths: false,
            },
            telemetry: crate::config::TelemetryConfig::default(),
            admission: Arc::new(RequestAdmission::new(64, 16, Duration::from_secs(300))),
            model: "text-model".to_string(),
            vlm_model: Some("vlm-model".to_string()),
            transcription_model: None,
            test_backend: Some(Arc::new(FakeService::default())),
        };

        let body = serde_json::to_vec(&json!({
            "model": "vlm-model",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe"},
                        {"type": "image_url", "image_url": {"url": "https://a.com/1.jpg"}},
                        {"type": "image_url", "image_url": {"url": "https://a.com/2.jpg"}},
                        {"type": "image_url", "image_url": {"url": "https://a.com/3.jpg"}}
                    ]
                }
            ],
            "max_tokens": 16,
            "stream": true
        }))
        .unwrap();

        let mut buffer = Cursor::new(Vec::new());
        stream_chat_completion_with_disconnect(&mut buffer, &body, &state, None).unwrap();

        let output = String::from_utf8(buffer.into_inner()).unwrap();
        assert!(output.starts_with("HTTP/1.1 400 Bad Request"));
        assert!(output.contains("\"TOO_MANY_IMAGES\""));
        assert!(output.contains("3 images, maximum allowed is 2"));
        assert!(!output.contains("text/event-stream"));
    }

    #[test]
    fn vlm_streaming_accepts_max_images() {
        let runtime = test_runtime(ModelState::Ready);
        runtime.set_vlm_model("vlm-model".to_string());
        let _ = runtime.mark_vlm_ready(1);
        let state = AppState {
            runtime,
            generation: GenerationConfig {
                temperature: 0.7,
                top_p: 0.9,
                max_tokens: 32,
            },
            limits: crate::config::RequestLimits {
                max_pending_requests: 64,
                max_active_requests: 16,
                max_prompt_tokens: 32_768,
                max_completion_tokens: 4_096,
                max_total_tokens_per_request: 65_536,
                request_timeout_seconds: 300,
                max_vlm_images: 3,
                max_audio_bytes: crate::config::DEFAULT_MAX_AUDIO_BYTES,
                max_chat_body_bytes: crate::config::DEFAULT_MAX_CHAT_BODY_BYTES,
                allow_local_image_paths: false,
            },
            telemetry: crate::config::TelemetryConfig::default(),
            admission: Arc::new(RequestAdmission::new(64, 16, Duration::from_secs(300))),
            model: "text-model".to_string(),
            vlm_model: Some("vlm-model".to_string()),
            transcription_model: None,
            test_backend: Some(Arc::new(StreamingService)),
        };

        let body = serde_json::to_vec(&json!({
            "model": "vlm-model",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe"},
                        {"type": "image_url", "image_url": {"url": "https://a.com/1.jpg"}},
                        {"type": "image_url", "image_url": {"url": "https://a.com/2.jpg"}},
                        {"type": "image_url", "image_url": {"url": "https://a.com/3.jpg"}}
                    ]
                }
            ],
            "max_tokens": 16,
            "stream": true
        }))
        .unwrap();

        let mut buffer = Cursor::new(Vec::new());
        stream_chat_completion_with_disconnect(&mut buffer, &body, &state, None).unwrap();

        let output = String::from_utf8(buffer.into_inner()).unwrap();
        assert!(output.contains("text/event-stream"));
        assert!(output.contains("chat.completion.chunk"));
        assert!(output.contains("data: [DONE]"));
    }

    #[test]
    fn vlm_text_only_path_ignores_image_count_cap() {
        let runtime = test_runtime(ModelState::Ready);
        runtime.set_vlm_model("vlm-model".to_string());
        let _ = runtime.mark_vlm_ready(1);
        let service = Arc::new(FakeService {
            response: Mutex::new(Some(ChatCompletionResponse {
                request_id: "req-text-vlm".to_string(),
                model: "vlm-model".to_string(),
                text: "text-only VLM response".to_string(),
                finish_reason: "stop".to_string(),
                prompt_tokens: 3,
                completion_tokens: 4,
                ..Default::default()
            })),
        });
        let state = AppState {
            runtime,
            generation: GenerationConfig {
                temperature: 0.7,
                top_p: 0.9,
                max_tokens: 32,
            },
            limits: crate::config::RequestLimits {
                max_pending_requests: 64,
                max_active_requests: 16,
                max_prompt_tokens: 32_768,
                max_completion_tokens: 4_096,
                max_total_tokens_per_request: 65_536,
                request_timeout_seconds: 300,
                max_vlm_images: 0,
                max_audio_bytes: crate::config::DEFAULT_MAX_AUDIO_BYTES,
                max_chat_body_bytes: crate::config::DEFAULT_MAX_CHAT_BODY_BYTES,
                allow_local_image_paths: false,
            },
            telemetry: crate::config::TelemetryConfig::default(),
            admission: Arc::new(RequestAdmission::new(64, 16, Duration::from_secs(300))),
            model: "text-model".to_string(),
            vlm_model: Some("vlm-model".to_string()),
            transcription_model: None,
            test_backend: Some(service),
        };

        let body = serde_json::to_vec(&json!({
            "model": "vlm-model",
            "messages": [{"role": "user", "content": "just text"}],
            "max_tokens": 16
        }))
        .unwrap();

        let response =
            response_for_request("POST /v1/chat/completions HTTP/1.1\r\n", &body, &state);
        assert_eq!(response.status, "200 OK");
        assert!(response.body.contains("\"text-only VLM response\""));
    }

    /// Service that always returns a cancelled response (finish_reason = "cancelled").
    /// Used to verify VLM lifecycle does NOT transition to Ready on cancelled/no-load.
    #[derive(Default)]
    struct CancelledResponseService;

    impl ChatCompletionService for CancelledResponseService {
        fn complete(
            &self,
            request: ChatCompletionRequest,
        ) -> Result<ChatCompletionResponse, GatewayError> {
            Ok(ChatCompletionResponse {
                request_id: request.request_id,
                model: request.model,
                text: String::new(),
                finish_reason: "cancelled".to_string(),
                prompt_tokens: 0,
                completion_tokens: 0,
                ..Default::default()
            })
        }

        fn stream(
            &self,
            request: ChatCompletionRequest,
            on_delta: &mut dyn FnMut(ChatCompletionDelta) -> Result<(), GatewayError>,
        ) -> Result<ChatCompletionResponse, GatewayError> {
            on_delta(text_delta("par"))?;
            Ok(ChatCompletionResponse {
                request_id: request.request_id,
                model: request.model,
                text: "partial".to_string(),
                finish_reason: "cancelled".to_string(),
                prompt_tokens: 5,
                completion_tokens: 1,
                ..Default::default()
            })
        }
    }

    #[test]
    fn vlm_lifecycle_non_streaming_cancelled_response_does_not_mark_ready() {
        let runtime = RuntimeState::new("text-model");
        let mut status = ModelStatus::new("text-model");
        status.set_state(ModelState::Ready);
        runtime.set_status(status).unwrap();
        runtime.set_vlm_model("vlm-model".to_string());
        runtime.mark_vlm_ready(5).unwrap();

        let service = Arc::new(CancelledResponseService);
        let state = AppState {
            runtime: runtime.clone(),
            generation: GenerationConfig {
                temperature: 0.7,
                top_p: 0.9,
                max_tokens: 32,
            },
            limits: crate::config::RequestLimits {
                max_pending_requests: 64,
                max_active_requests: 16,
                max_prompt_tokens: 32_768,
                max_completion_tokens: 4_096,
                max_total_tokens_per_request: 65_536,
                request_timeout_seconds: 300,
                max_vlm_images: 5,
                max_audio_bytes: crate::config::DEFAULT_MAX_AUDIO_BYTES,
                max_chat_body_bytes: crate::config::DEFAULT_MAX_CHAT_BODY_BYTES,
                allow_local_image_paths: false,
            },
            telemetry: crate::config::TelemetryConfig::default(),
            admission: Arc::new(RequestAdmission::new(64, 16, Duration::from_secs(300))),
            model: "text-model".to_string(),
            vlm_model: Some("vlm-model".to_string()),
            transcription_model: None,
            test_backend: Some(service),
        };

        let body = serde_json::to_vec(&json!({
            "model": "vlm-model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 16
        }))
        .unwrap();

        let response =
            response_for_request("POST /v1/chat/completions HTTP/1.1\r\n", &body, &state);
        assert_eq!(response.status, "200 OK");

        let vlm_status = runtime.snapshot_vlm().unwrap();
        assert_eq!(vlm_status.state, ModelState::Ready);
        assert!(vlm_status.ready);
        assert_eq!(vlm_status.last_warmup_latency_ms, Some(5));
    }

    #[test]
    fn vlm_lifecycle_streaming_cancelled_response_does_not_mark_ready() {
        let runtime = RuntimeState::new("text-model");
        let mut status = ModelStatus::new("text-model");
        status.set_state(ModelState::Ready);
        runtime.set_status(status).unwrap();
        runtime.set_vlm_model("vlm-model".to_string());
        runtime.mark_vlm_ready(6).unwrap();

        let service = Arc::new(CancelledResponseService);
        let state = AppState {
            runtime: runtime.clone(),
            generation: GenerationConfig {
                temperature: 0.7,
                top_p: 0.9,
                max_tokens: 32,
            },
            limits: crate::config::RequestLimits {
                max_pending_requests: 64,
                max_active_requests: 16,
                max_prompt_tokens: 32_768,
                max_completion_tokens: 4_096,
                max_total_tokens_per_request: 65_536,
                request_timeout_seconds: 300,
                max_vlm_images: 5,
                max_audio_bytes: crate::config::DEFAULT_MAX_AUDIO_BYTES,
                max_chat_body_bytes: crate::config::DEFAULT_MAX_CHAT_BODY_BYTES,
                allow_local_image_paths: false,
            },
            telemetry: crate::config::TelemetryConfig::default(),
            admission: Arc::new(RequestAdmission::new(64, 16, Duration::from_secs(300))),
            model: "text-model".to_string(),
            vlm_model: Some("vlm-model".to_string()),
            transcription_model: None,
            test_backend: Some(service),
        };

        let body = serde_json::to_vec(&json!({
            "model": "vlm-model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 16,
            "stream": true
        }))
        .unwrap();

        let mut buffer = Cursor::new(Vec::new());
        stream_chat_completion_with_disconnect(&mut buffer, &body, &state, None).unwrap();

        let vlm_status = runtime.snapshot_vlm().unwrap();
        assert_eq!(vlm_status.state, ModelState::Ready);
        assert!(vlm_status.ready);
        assert_eq!(vlm_status.last_warmup_latency_ms, Some(6));
    }

    #[test]
    fn bound_port_cannot_be_reused_by_second_server() {
        let mut config = RuntimeConfig::default();
        config.server.port = 0;
        let first = HttpServer::bind(config.clone(), RuntimeState::new("model")).unwrap();
        config.server.port = first.local_addr().port();

        let error = match HttpServer::bind(config, RuntimeState::new("model")) {
            Ok(_) => panic!("second server unexpectedly reused active port"),
            Err(error) => error,
        };

        assert_eq!(
            match error {
                GatewayError::Io(error) => Some(error.kind()),
                _ => None,
            },
            Some(std::io::ErrorKind::AddrInUse)
        );
    }

    #[test]
    fn shutdown_during_active_request_is_bounded() {
        let mut config = RuntimeConfig::default();
        config.server.port = 0;
        let server = HttpServer::bind(config, RuntimeState::new("model")).unwrap();
        let address = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let server_shutdown = shutdown.clone();
        let server_thread = thread::spawn(move || {
            server
                .serve_until(&server_shutdown, Duration::from_millis(100))
                .unwrap();
        });
        let mut client = TcpStream::connect(address).unwrap();
        client
            .write_all(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 100\r\n\r\n{")
            .unwrap();
        thread::sleep(Duration::from_millis(50));

        let started = Instant::now();
        shutdown.store(true, Ordering::Relaxed);
        server_thread.join().unwrap();

        assert!(started.elapsed() < Duration::from_millis(500));
        drop(client);
    }

    #[test]
    fn waiting_for_a_connection_ends_when_a_client_connects() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let started = Instant::now();
        wait_for_connection(&listener, Duration::from_millis(30));
        assert!(started.elapsed() >= Duration::from_millis(25));
        assert!(listener.accept().is_err());

        let address = listener.local_addr().unwrap();
        let client = thread::spawn(move || TcpStream::connect(address).unwrap());
        let started = Instant::now();
        wait_for_connection(&listener, Duration::from_secs(10));
        assert!(started.elapsed() < Duration::from_secs(5));
        assert!(listener.accept().is_ok());
        client.join().unwrap();
    }

    #[test]
    fn disconnect_monitor_reports_a_closed_client_and_stops_without_waiting() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let mut time_to_stop = Duration::ZERO;
        for _ in 0..10 {
            let mut client = TcpStream::connect(address).unwrap();
            let (mut server, _) = listener.accept().unwrap();
            let monitor = DisconnectMonitor::start(server.try_clone().unwrap()).unwrap();
            let disconnected = monitor.disconnected();
            thread::sleep(Duration::from_millis(5));
            let started = Instant::now();
            drop(monitor);
            time_to_stop += started.elapsed();
            assert!(!disconnected.load(Ordering::Relaxed));
            server.write_all(b"response").unwrap();
            drop(server);
            let mut received = String::new();
            client.read_to_string(&mut received).unwrap();
            assert_eq!(received, "response");
        }
        assert!(time_to_stop < Duration::from_millis(200));

        let client = TcpStream::connect(address).unwrap();
        let (server, _) = listener.accept().unwrap();
        let monitor = DisconnectMonitor::start(server).unwrap();
        let disconnected = monitor.disconnected();
        drop(client);
        let deadline = Instant::now() + Duration::from_secs(5);
        while !disconnected.load(Ordering::Relaxed) && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(1));
        }
        assert!(disconnected.load(Ordering::Relaxed));
    }

    #[test]
    fn request_body_arriving_after_headers_still_gets_a_response() {
        let mut config = RuntimeConfig::default();
        config.server.port = 0;
        let server = HttpServer::bind(config, RuntimeState::new("model")).unwrap();
        let address = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let server_shutdown = shutdown.clone();
        let server_thread = thread::spawn(move || {
            server
                .serve_until(&server_shutdown, Duration::from_millis(100))
                .unwrap();
        });
        let mut client = TcpStream::connect(address).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        client
            .write_all(b"POST /missing HTTP/1.1\r\nContent-Length: 2\r\n\r\n")
            .unwrap();
        thread::sleep(Duration::from_millis(100));
        client.write_all(b"{}").unwrap();

        let mut response = String::new();
        client.read_to_string(&mut response).unwrap();
        shutdown.store(true, Ordering::Relaxed);
        server_thread.join().unwrap();

        assert!(response.starts_with("HTTP/1.1 404"), "{response:?}");
    }

    struct ToolService {
        received: Mutex<Vec<ChatCompletionRequest>>,
        deltas: Vec<ChatCompletionDelta>,
        result: fn() -> Result<ChatCompletionResponse, GatewayError>,
    }

    impl ToolService {
        fn new(
            deltas: Vec<ChatCompletionDelta>,
            result: fn() -> Result<ChatCompletionResponse, GatewayError>,
        ) -> Arc<Self> {
            Arc::new(Self {
                received: Mutex::new(Vec::new()),
                deltas,
                result,
            })
        }
    }

    impl ChatCompletionService for ToolService {
        fn complete(
            &self,
            request: ChatCompletionRequest,
        ) -> Result<ChatCompletionResponse, GatewayError> {
            self.received.lock().unwrap().push(request);
            (self.result)()
        }

        fn stream(
            &self,
            request: ChatCompletionRequest,
            on_delta: &mut dyn FnMut(ChatCompletionDelta) -> Result<(), GatewayError>,
        ) -> Result<ChatCompletionResponse, GatewayError> {
            self.received.lock().unwrap().push(request);
            for delta in &self.deltas {
                on_delta(delta.clone())?;
            }
            (self.result)()
        }
    }

    fn weather_call(id: &str) -> ToolCall {
        ToolCall {
            id: id.to_string(),
            kind: ToolKind::Function,
            function: FunctionCall {
                name: "weather".to_string(),
                arguments: "{}".to_string(),
            },
        }
    }

    fn tool_response() -> Result<ChatCompletionResponse, GatewayError> {
        Ok(ChatCompletionResponse {
            request_id: "req-1".to_string(),
            model: "test-model".to_string(),
            finish_reason: "tool_calls".to_string(),
            tool_calls: vec![weather_call("call_1")],
            ..Default::default()
        })
    }

    fn tools_not_supported() -> Result<ChatCompletionResponse, GatewayError> {
        Err(GatewayError::ToolsNotSupported(
            "model 'test-model' does not support tool calling".to_string(),
        ))
    }

    fn tool_request(model: &str, stream: bool) -> Vec<u8> {
        serde_json::to_vec(&json!({
            "model": model,
            "messages": [{"role": "user", "content": "weather?"}],
            "tools": [{"type": "function", "function": {"name": "weather"}}],
            "stream": stream,
        }))
        .unwrap()
    }

    fn stream_body(state: &AppState, body: &[u8]) -> String {
        let mut buffer = Cursor::new(Vec::new());
        stream_chat_completion_with_disconnect(&mut buffer, body, state, None).unwrap();
        String::from_utf8(buffer.into_inner()).unwrap()
    }

    fn sse_events(body: &str) -> Vec<Value> {
        body.lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter(|data| *data != "[DONE]")
            .map(|data| serde_json::from_str(data).unwrap())
            .collect()
    }

    #[test]
    fn chat_completion_returns_tool_calls() {
        let service = ToolService::new(Vec::new(), tool_response);
        let state = test_state(ModelState::Ready, service.clone());

        let response = response_for_request(
            "POST /v1/chat/completions HTTP/1.1\r\n",
            &tool_request("test-model", false),
            &state,
        );

        assert_eq!(response.status, "200 OK");
        let body: Value = serde_json::from_str(&response.body).unwrap();
        let choice = &body["choices"][0];
        assert_eq!(choice["finish_reason"], "tool_calls");
        assert_eq!(choice["message"]["content"], Value::Null);
        assert_eq!(
            choice["message"]["tool_calls"],
            json!([weather_call("call_1")])
        );
        assert!(service.received.lock().unwrap()[0].tools.is_some());
    }

    #[test]
    fn streaming_chat_completion_writes_tool_call_chunks() {
        let service = ToolService::new(
            vec![
                ChatCompletionDelta {
                    reasoning: Some("why".to_string()),
                    ..Default::default()
                },
                text_delta("Checking."),
                ChatCompletionDelta {
                    tool_calls: vec![ToolCallDelta {
                        index: 0,
                        call: weather_call("call_1"),
                    }],
                    ..Default::default()
                },
            ],
            tool_response,
        );
        let state = test_state(ModelState::Ready, service);

        let body = stream_body(&state, &tool_request("test-model", true));

        let events = sse_events(&body);
        let deltas: Vec<&Value> = events
            .iter()
            .map(|event| &event["choices"][0]["delta"])
            .collect();
        assert_eq!(
            deltas,
            [
                &json!({"role": "assistant", "reasoning_content": "why"}),
                &json!({"role": "assistant", "content": "Checking."}),
                &json!({
                    "role": "assistant",
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "weather", "arguments": "{}"},
                    }],
                }),
                &json!({}),
            ]
        );
        assert_eq!(events[3]["choices"][0]["finish_reason"], "tool_calls");
        assert!(body.ends_with("data: [DONE]\n\n"));
    }

    #[test]
    fn model_without_tool_support_returns_its_own_error_code() {
        let state = test_state(
            ModelState::Ready,
            ToolService::new(Vec::new(), tools_not_supported),
        );

        let response = response_for_request(
            "POST /v1/chat/completions HTTP/1.1\r\n",
            &tool_request("test-model", false),
            &state,
        );
        let streamed = stream_body(&state, &tool_request("test-model", true));

        assert_eq!(response.status, "400 Bad Request");
        assert!(response.body.contains("\"TOOLS_NOT_SUPPORTED\""));
        assert!(response.body.contains("test-model"));
        assert!(streamed.starts_with("HTTP/1.1 400 Bad Request"));
        assert!(streamed.contains("\"TOOLS_NOT_SUPPORTED\""));
    }

    #[test]
    fn vlm_requests_cannot_use_tools() {
        let state = vlm_ready_state("vlm-model");
        let history = serde_json::to_vec(&json!({
            "model": "vlm-model",
            "messages": [{"role": "tool", "tool_call_id": "call_1", "content": "x"}],
        }))
        .unwrap();

        for body in [tool_request("vlm-model", false), history] {
            let response =
                response_for_request("POST /v1/chat/completions HTTP/1.1\r\n", &body, &state);
            let streamed = stream_body(&state, &body);

            assert_eq!(response.status, "400 Bad Request");
            assert!(response.body.contains("\"TOOLS_NOT_SUPPORTED\""));
            assert!(response.body.contains("vlm-model"));
            assert!(streamed.starts_with("HTTP/1.1 400 Bad Request"));
            assert!(streamed.contains("\"TOOLS_NOT_SUPPORTED\""));
        }
    }

    #[test]
    fn vlm_request_with_tool_choice_none_succeeds() {
        let state = vlm_ready_state("vlm-model");
        let body = serde_json::to_vec(&json!({
            "model": "vlm-model",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "weather"}}],
            "tool_choice": "none",
        }))
        .unwrap();

        let response =
            response_for_request("POST /v1/chat/completions HTTP/1.1\r\n", &body, &state);

        assert_eq!(response.status, "200 OK");
    }

    #[test]
    fn unsupported_tool_choice_returns_invalid_request() {
        let service = ToolService::new(Vec::new(), tool_response);
        let state = test_state(ModelState::Ready, service.clone());
        let body = serde_json::to_vec(&json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "weather"}}],
            "tool_choice": "required",
        }))
        .unwrap();

        let response =
            response_for_request("POST /v1/chat/completions HTTP/1.1\r\n", &body, &state);

        assert_eq!(response.status, "400 Bad Request");
        assert!(response.body.contains("\"INVALID_REQUEST\""));
        assert!(service.received.lock().unwrap().is_empty());
    }

    struct TranscriptionService {
        result: Result<TranscriptionResponse, String>,
        seen: Mutex<Vec<TranscriptionRequest>>,
    }

    impl TranscriptionService {
        fn ok() -> Arc<Self> {
            Arc::new(Self {
                result: Ok(TranscriptionResponse {
                    request_id: "audio-1".to_string(),
                    model: "whisper-model".to_string(),
                    task: AudioTask::Transcribe,
                    text: " Hello world.".to_string(),
                    language: "english".to_string(),
                    language_code: "en".to_string(),
                    duration: 1.2,
                    segments: vec![],
                    words: vec![],
                    audio_decode_latency_ms: None,
                    inference_latency_ms: None,
                }),
                seen: Mutex::new(Vec::new()),
            })
        }
    }

    impl ChatCompletionService for TranscriptionService {
        fn complete(
            &self,
            _request: ChatCompletionRequest,
        ) -> Result<ChatCompletionResponse, GatewayError> {
            Err(GatewayError::Protocol("chat is not used".to_string()))
        }

        fn transcribe(
            &self,
            request: TranscriptionRequest,
        ) -> Result<TranscriptionResponse, GatewayError> {
            self.seen.lock().unwrap().push(request);
            self.result.clone().map_err(GatewayError::InvalidRequest)
        }
    }

    fn audio_state(
        transcription: Option<ModelState>,
        service: Arc<TranscriptionService>,
    ) -> AppState {
        let mut state = test_state(ModelState::Ready, service);
        if let Some(model_state) = transcription {
            state.transcription_model = Some("whisper-model".to_string());
            state
                .runtime
                .set_transcription_model("whisper-model".to_string());
            if model_state == ModelState::Ready {
                state.runtime.mark_transcription_ready(5);
            } else {
                state.runtime.set_transcription_state(model_state);
            }
        }
        state
    }

    fn audio_body(model: &str, extra: &[(&str, &str)]) -> Vec<u8> {
        let mut fields = vec![("model", model)];
        fields.extend_from_slice(extra);
        crate::audio::tests::multipart_body(&fields, Some(("clip.wav", b"RIFFdata")))
    }

    fn audio_content_type() -> String {
        format!(
            "multipart/form-data; boundary={}",
            crate::audio::tests::BOUNDARY
        )
    }

    #[test]
    fn audio_transcription_returns_openai_json_and_forwards_audio() {
        let service = TranscriptionService::ok();
        let state = audio_state(Some(ModelState::Ready), service.clone());
        let response = handle_audio_request(
            AudioTask::Transcribe,
            Some(&audio_content_type()),
            &audio_body("whisper-model", &[("language", "en")]),
            &state,
            None,
        );

        assert_eq!(response.status, "200 OK", "{}", response.body);
        assert_eq!(response.content_type, "application/json");
        let body: serde_json::Value = serde_json::from_str(&response.body).unwrap();
        assert_eq!(body["text"], "Hello world.");
        assert_eq!(body["language"], "en");
        assert_eq!(body["duration"], 1.2);
        let seen = service.seen.lock().unwrap();
        assert_eq!(seen.len(), 1);
        assert_eq!(
            seen[0].audio_base64,
            crate::audio::base64_encode(b"RIFFdata")
        );
        assert_eq!(seen[0].language.as_deref(), Some("en"));
        assert_eq!(seen[0].task, AudioTask::Transcribe);
    }

    #[test]
    fn audio_translation_renders_text_format() {
        let service = TranscriptionService::ok();
        let state = audio_state(Some(ModelState::Ready), service.clone());
        let response = handle_audio_request(
            AudioTask::Translate,
            Some(&audio_content_type()),
            &audio_body("whisper-model", &[("response_format", "text")]),
            &state,
            None,
        );

        assert_eq!(response.status, "200 OK");
        assert_eq!(response.body, "Hello world.\n");
        assert!(response.content_type.starts_with("text/plain"));
        assert_eq!(service.seen.lock().unwrap()[0].task, AudioTask::Translate);
    }

    #[test]
    fn audio_request_rejections_do_not_reach_the_worker() {
        let cases = [
            (
                None,
                "whisper-model",
                "404 Not Found",
                "TRANSCRIPTION_NOT_CONFIGURED",
            ),
            (
                Some(ModelState::Ready),
                "other-model",
                "400 Bad Request",
                "INVALID_REQUEST",
            ),
            (
                Some(ModelState::WarmingUp),
                "whisper-model",
                "503 Service Unavailable",
                "MODEL_NOT_READY",
            ),
            (
                Some(ModelState::Failed),
                "whisper-model",
                "503 Service Unavailable",
                "MODEL_LOAD_FAILED",
            ),
        ];
        for (model_state, model, status, code) in cases {
            let service = TranscriptionService::ok();
            let state = audio_state(model_state, service.clone());
            let response = handle_audio_request(
                AudioTask::Transcribe,
                Some(&audio_content_type()),
                &audio_body(model, &[]),
                &state,
                None,
            );
            assert_eq!(response.status, status, "{}", response.body);
            assert!(response.body.contains(code), "{}", response.body);
            assert!(service.seen.lock().unwrap().is_empty());
        }
    }

    #[test]
    fn audio_worker_invalid_request_maps_to_400() {
        let service = Arc::new(TranscriptionService {
            result: Err("unable to decode audio".to_string()),
            seen: Mutex::new(Vec::new()),
        });
        let state = audio_state(Some(ModelState::Ready), service);
        let response = handle_audio_request(
            AudioTask::Transcribe,
            Some(&audio_content_type()),
            &audio_body("whisper-model", &[]),
            &state,
            None,
        );
        assert_eq!(response.status, "400 Bad Request");
        assert!(response.body.contains("unable to decode audio"));
    }

    #[test]
    fn models_endpoints_report_transcription_model() {
        let state = audio_state(Some(ModelState::WarmingUp), TranscriptionService::ok());
        let models = response_for_request("GET /models HTTP/1.1\r\n", &[], &state);
        assert!(models.body.contains("\"whisper-model\""), "{}", models.body);

        let ready =
            response_for_request("GET /models/whisper-model/ready HTTP/1.1\r\n", &[], &state);
        assert_eq!(ready.status, "503 Service Unavailable");
        state.runtime.mark_transcription_ready(3);
        let ready =
            response_for_request("GET /models/whisper-model/ready HTTP/1.1\r\n", &[], &state);
        assert_eq!(ready.status, "200 OK");
        let status =
            response_for_request("GET /models/whisper-model/status HTTP/1.1\r\n", &[], &state);
        assert!(status.body.contains("\"ready\":true"), "{}", status.body);
    }

    #[test]
    fn oversized_audio_upload_is_rejected_before_reading_the_body() {
        let mut config = RuntimeConfig::default();
        config.server.port = 0;
        config.limits.max_audio_bytes = 1024;
        config.worker.transcription_model = Some("whisper-model".to_string());
        let server = HttpServer::bind(config, RuntimeState::new("model")).unwrap();
        let address = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let server_shutdown = shutdown.clone();
        let server_thread = thread::spawn(move || {
            server
                .serve_until(&server_shutdown, Duration::from_millis(100))
                .unwrap();
        });
        let mut client = TcpStream::connect(address).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let declared = 1024 + crate::audio::MULTIPART_OVERHEAD_BYTES + 1;
        client
            .write_all(
                format!(
                    "POST /v1/audio/transcriptions HTTP/1.1\r\nContent-Type: multipart/form-data; boundary=x\r\nContent-Length: {declared}\r\n\r\n"
                )
                .as_bytes(),
            )
            .unwrap();

        let mut response = String::new();
        client.read_to_string(&mut response).unwrap();
        shutdown.store(true, Ordering::Relaxed);
        server_thread.join().unwrap();

        assert!(response.starts_with("HTTP/1.1 413"), "{response:?}");
        assert!(response.contains("AUDIO_TOO_LARGE"));
    }

    struct SpeechService {
        result: Result<Vec<u8>, GatewayError>,
        seen: Mutex<Vec<SpeechRequest>>,
    }

    impl SpeechService {
        fn new(result: Result<Vec<u8>, GatewayError>) -> Arc<Self> {
            Arc::new(Self {
                result,
                seen: Mutex::new(Vec::new()),
            })
        }
    }

    impl ChatCompletionService for SpeechService {
        fn complete(
            &self,
            _request: ChatCompletionRequest,
        ) -> Result<ChatCompletionResponse, GatewayError> {
            Err(GatewayError::Protocol("chat is not used".to_string()))
        }

        fn synthesize(&self, request: SpeechRequest) -> Result<SpeechResponse, GatewayError> {
            let response = SpeechResponse {
                request_id: request.request_id.clone(),
                model: request.model.clone(),
                audio_base64: String::new(),
                duration: 1.0,
                inference_latency_ms: None,
                audio_encode_latency_ms: None,
            };
            self.seen.lock().unwrap().push(request);
            match &self.result {
                Ok(audio) => Ok(SpeechResponse {
                    audio_base64: crate::audio::base64_encode(audio),
                    ..response
                }),
                Err(GatewayError::InvalidRequest(message)) => {
                    Err(GatewayError::InvalidRequest(message.clone()))
                }
                Err(err) => Err(GatewayError::Protocol(err.to_string())),
            }
        }
    }

    fn state_with_kind(
        kind: Option<ModelKind>,
        model_state: ModelState,
        backend: Arc<dyn ChatCompletionService>,
    ) -> AppState {
        let state = test_state(model_state, backend);
        let mut status = state.runtime.snapshot().unwrap();
        status.kind = kind;
        state.runtime.set_status(status).unwrap();
        state
    }

    fn speech_body(model: &str) -> Vec<u8> {
        json!({
            "model": model,
            "input": "private words",
            "voice": "F1",
            "language": "en",
            "response_format": "opus",
        })
        .to_string()
        .into_bytes()
    }

    fn error_body(response: &HttpResponse) -> Value {
        serde_json::from_str::<Value>(&response.body).unwrap()["error"].clone()
    }

    #[test]
    fn standalone_transcription_instance_serves_only_transcriptions() {
        let service = TranscriptionService::ok();
        let state = state_with_kind(
            Some(ModelKind::SpeechToText),
            ModelState::Ready,
            service.clone(),
        );
        let response = handle_audio_request(
            AudioTask::Transcribe,
            Some(&audio_content_type()),
            &audio_body("test-model", &[]),
            &state,
            None,
        );
        assert_eq!(response.status, "200 OK", "{}", response.body);
        assert_eq!(service.seen.lock().unwrap().len(), 1);

        let ready = response_for_request("GET /ready HTTP/1.1\r\n", &[], &state);
        assert_eq!(ready.status, "200 OK");
        assert!(ready.body.contains("\"model\":\"test-model\""));

        for body in [b"not json".as_slice(), b"{}"] {
            let chat = handle_chat_completion(body, &state, None);
            assert_eq!(chat.status, "404 Not Found");
            assert_eq!(error_body(&chat)["code"], "ENDPOINT_NOT_SERVED");
            assert_eq!(error_body(&chat)["type"], "invalid_request_error");
        }
        assert!(stream_body(&state, b"{}").starts_with("HTTP/1.1 404"));
        let speech = handle_speech_request(&speech_body("test-model"), &state, None).unwrap_err();
        assert_eq!(speech.status, "404 Not Found");
    }

    struct ImageService {
        result: Result<Vec<u8>, GatewayError>,
        seen: Mutex<Vec<ImageRequest>>,
    }

    impl ImageService {
        fn new(result: Result<Vec<u8>, GatewayError>) -> Arc<Self> {
            Arc::new(Self {
                result,
                seen: Mutex::new(Vec::new()),
            })
        }
    }

    impl ChatCompletionService for ImageService {
        fn complete(
            &self,
            _request: ChatCompletionRequest,
        ) -> Result<ChatCompletionResponse, GatewayError> {
            Err(GatewayError::Protocol("chat is not used".to_string()))
        }

        fn generate_images(&self, request: ImageRequest) -> Result<ImageResponse, GatewayError> {
            let (request_id, model) = (request.request_id.clone(), request.model.clone());
            self.seen.lock().unwrap().push(request);
            match &self.result {
                Ok(image) => Ok(ImageResponse {
                    request_id,
                    model,
                    images_base64: vec![crate::audio::base64_encode(image)],
                    width: 1024,
                    height: 1024,
                    seed: 3,
                    text_encode_latency_ms: None,
                    denoise_latency_ms: None,
                    decode_latency_ms: None,
                    image_encode_latency_ms: None,
                }),
                Err(GatewayError::InvalidRequest(message)) => {
                    Err(GatewayError::InvalidRequest(message.clone()))
                }
                Err(err) => Err(GatewayError::Protocol(err.to_string())),
            }
        }
    }

    fn image_body(model: &str) -> Vec<u8> {
        json!({"model": model, "prompt": "private words"})
            .to_string()
            .into_bytes()
    }

    #[test]
    fn image_instance_returns_images_and_serves_nothing_else() {
        let service = ImageService::new(Ok(b"PNG".to_vec()));
        let state = state_with_kind(
            Some(ModelKind::ImageGeneration),
            ModelState::Ready,
            service.clone(),
        );
        let body = image_body("test-model");
        let response = handle_image_request(ImageTask::Generate, None, &body, &state, None);
        assert_eq!(response.status, "200 OK", "{}", response.body);
        let rendered: Value = serde_json::from_str(&response.body).unwrap();
        assert_eq!(rendered["data"][0]["b64_json"], "UE5H");
        assert_eq!(service.seen.lock().unwrap()[0].prompt, "private words");

        let chat = handle_chat_completion(b"{}", &state, None);
        assert_eq!(error_body(&chat)["code"], "ENDPOINT_NOT_SERVED");
    }

    #[test]
    fn image_failures_keep_the_prompt_out_of_the_error() {
        let ready = Some(ModelKind::ImageGeneration);
        let failure = |message: &str| Err(GatewayError::Protocol(message.to_string()));
        let cases = [
            (
                Some(ModelKind::Chat),
                ModelState::Ready,
                "test-model",
                Ok(vec![1]),
                "404 Not Found",
            ),
            (
                None,
                ModelState::LoadingWeights,
                "test-model",
                Ok(vec![1]),
                "503 Service Unavailable",
            ),
            (
                ready,
                ModelState::WarmingUp,
                "test-model",
                Ok(vec![1]),
                "503 Service Unavailable",
            ),
            (
                ready,
                ModelState::Ready,
                "other-model",
                Ok(vec![1]),
                "400 Bad Request",
            ),
            (
                ready,
                ModelState::Ready,
                "test-model",
                Err(GatewayError::InvalidRequest("cannot edit".to_string())),
                "400 Bad Request",
            ),
            (
                ready,
                ModelState::Ready,
                "test-model",
                failure("image generation failed (RuntimeError)"),
                "502 Bad Gateway",
            ),
        ];
        for (kind, model_state, model, result, expected) in cases {
            let state = state_with_kind(kind, model_state, ImageService::new(result));
            let body = image_body(model);
            let response = handle_image_request(ImageTask::Generate, None, &body, &state, None);
            assert_eq!(response.status, expected, "{}", response.body);
            assert!(!response.body.contains("private"), "{}", response.body);
        }
    }

    #[test]
    fn speech_instance_returns_audio_and_serves_nothing_else() {
        let service = SpeechService::new(Ok(b"OggS\x00\xff".to_vec()));
        let state = state_with_kind(
            Some(ModelKind::TextToSpeech),
            ModelState::Ready,
            service.clone(),
        );
        let clip = handle_speech_request(&speech_body("test-model"), &state, None)
            .unwrap_or_else(|response| panic!("{}", response.body));
        assert_eq!(clip.content_type, "audio/ogg");
        assert_eq!(clip.audio, b"OggS\x00\xff");
        assert_eq!(service.seen.lock().unwrap()[0].input, "private words");

        let chat = handle_chat_completion(b"{}", &state, None);
        assert_eq!(chat.status, "404 Not Found");
        let audio = handle_audio_request(
            AudioTask::Transcribe,
            Some(&audio_content_type()),
            &audio_body("test-model", &[]),
            &state,
            None,
        );
        assert_eq!(audio.status, "404 Not Found");
    }

    #[test]
    fn speech_failures_keep_the_input_out_of_the_error() {
        let ready = Some(ModelKind::TextToSpeech);
        let cases = [
            (
                ready,
                ModelState::Ready,
                "other-model",
                Ok(vec![1]),
                "400 Bad Request",
            ),
            (
                ready,
                ModelState::Ready,
                "test-model",
                Err(GatewayError::InvalidRequest("unknown voice".to_string())),
                "400 Bad Request",
            ),
            (
                ready,
                ModelState::Ready,
                "test-model",
                Err(GatewayError::Protocol("synthesis failed".to_string())),
                "502 Bad Gateway",
            ),
            (
                ready,
                ModelState::Ready,
                "test-model",
                Ok(Vec::new()),
                "502 Bad Gateway",
            ),
            (
                ready,
                ModelState::LoadingWeights,
                "test-model",
                Ok(vec![1]),
                "503 Service Unavailable",
            ),
            (
                None,
                ModelState::LoadingWeights,
                "test-model",
                Ok(vec![1]),
                "503 Service Unavailable",
            ),
            (
                None,
                ModelState::Ready,
                "test-model",
                Ok(vec![1]),
                "404 Not Found",
            ),
        ];
        for (kind, model_state, model, result, status) in cases {
            let state = state_with_kind(kind, model_state, SpeechService::new(result));
            let response = handle_speech_request(&speech_body(model), &state, None).unwrap_err();
            assert_eq!(response.status, status, "{}", response.body);
            assert!(!response.body.contains("private"), "{}", response.body);
            assert!(error_body(&response)["message"].is_string());
            assert!(error_body(&response)["type"].is_string());
        }
    }

    #[test]
    fn speech_request_returns_429_when_the_queue_is_full() {
        let mut state = state_with_kind(
            Some(ModelKind::TextToSpeech),
            ModelState::Ready,
            SpeechService::new(Ok(vec![1])),
        );
        state.admission = Arc::new(RequestAdmission::new(0, 1, Duration::from_secs(1)));
        let _permit = state
            .admission
            .acquire()
            .unwrap_or_else(|response| panic!("{}", response.body));
        let response = handle_speech_request(&speech_body("test-model"), &state, None).unwrap_err();
        assert_eq!(response.status, "429 Too Many Requests");
        assert_eq!(error_body(&response)["type"], "rate_limit_error");
    }

    struct RetrievalService {
        result: Result<Vec<f32>, GatewayError>,
    }

    impl RetrievalService {
        fn values(&self) -> Result<&[f32], GatewayError> {
            match &self.result {
                Ok(values) => Ok(values),
                Err(GatewayError::InvalidRequest(message)) => {
                    Err(GatewayError::InvalidRequest(message.clone()))
                }
                Err(err) => Err(GatewayError::Protocol(err.to_string())),
            }
        }
    }

    impl ChatCompletionService for RetrievalService {
        fn complete(
            &self,
            _request: ChatCompletionRequest,
        ) -> Result<ChatCompletionResponse, GatewayError> {
            Err(GatewayError::Protocol("chat is not used".to_string()))
        }

        fn embed(&self, request: EmbeddingRequest) -> Result<EmbeddingResponse, GatewayError> {
            let bytes: Vec<u8> = self
                .values()?
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            Ok(EmbeddingResponse {
                embeddings: vec![crate::audio::base64_encode(&bytes); request.inputs.len()],
                request_id: request.request_id,
                model: request.model,
                prompt_tokens: 5,
                tokenize_latency_ms: None,
                inference_latency_ms: None,
            })
        }

        fn rerank(&self, request: RerankRequest) -> Result<RerankResponse, GatewayError> {
            Ok(RerankResponse {
                request_id: request.request_id,
                model: request.model,
                scores: self
                    .values()?
                    .iter()
                    .map(|value| f64::from(*value))
                    .collect(),
                prompt_tokens: 5,
                tokenize_latency_ms: None,
                inference_latency_ms: None,
            })
        }
    }

    fn retrieval_body(task: RetrievalTask, model: &str) -> Vec<u8> {
        match task {
            RetrievalTask::Embed => json!({"model": model, "input": ["private a", "private b"]}),
            RetrievalTask::Rerank => json!({
                "model": model, "query": "private q", "documents": ["private a", "private b"]
            }),
        }
        .to_string()
        .into_bytes()
    }

    #[test]
    fn retrieval_instances_serve_only_their_own_endpoint() {
        let cases = [
            (
                ModelKind::Embedding,
                RetrievalTask::Embed,
                RetrievalTask::Rerank,
            ),
            (
                ModelKind::Rerank,
                RetrievalTask::Rerank,
                RetrievalTask::Embed,
            ),
        ];
        for (kind, served, refused) in cases {
            let service = Arc::new(RetrievalService {
                result: Ok(vec![0.25, 0.5]),
            });
            let state = state_with_kind(Some(kind), ModelState::Ready, service);
            let response = handle_retrieval_request(
                served,
                &retrieval_body(served, "test-model"),
                &state,
                None,
            );
            assert_eq!(response.status, "200 OK", "{}", response.body);
            let body: Value = serde_json::from_str(&response.body).unwrap();
            assert_eq!(body["usage"]["total_tokens"], 5);
            match served {
                RetrievalTask::Embed => {
                    assert_eq!(body["data"][1]["embedding"], json!([0.25, 0.5]));
                }
                RetrievalTask::Rerank => assert_eq!(body["results"][0]["index"], 1),
            }

            let response = handle_retrieval_request(
                refused,
                &retrieval_body(refused, "test-model"),
                &state,
                None,
            );
            assert_eq!(response.status, "404 Not Found");
            assert_eq!(error_body(&response)["code"], "ENDPOINT_NOT_SERVED");
            let chat = handle_chat_completion(b"{}", &state, None);
            assert_eq!(chat.status, "404 Not Found");
        }
    }

    #[test]
    fn retrieval_failures_keep_the_texts_out_of_the_error() {
        let failed = || Err(GatewayError::Protocol("forward failed".to_string()));
        let invalid = || {
            Err(GatewayError::InvalidRequest(
                "input 0 is too long".to_string(),
            ))
        };
        for (kind, task) in [
            (ModelKind::Embedding, RetrievalTask::Embed),
            (ModelKind::Rerank, RetrievalTask::Rerank),
        ] {
            let cases = [
                (Some(kind), ModelState::Ready, "other", Ok(vec![1.0]), "400"),
                (
                    Some(kind),
                    ModelState::Ready,
                    "test-model",
                    invalid(),
                    "400",
                ),
                (Some(kind), ModelState::Ready, "test-model", failed(), "502"),
                (
                    Some(kind),
                    ModelState::Ready,
                    "test-model",
                    Ok(vec![]),
                    "502",
                ),
                (
                    Some(kind),
                    ModelState::LoadingWeights,
                    "test-model",
                    Ok(vec![1.0]),
                    "503",
                ),
                (
                    None,
                    ModelState::LoadingWeights,
                    "test-model",
                    Ok(vec![1.0]),
                    "503",
                ),
                (None, ModelState::Ready, "test-model", Ok(vec![1.0]), "404"),
            ];
            for (kind, model_state, model, result, status) in cases {
                let service = Arc::new(RetrievalService { result });
                let state = state_with_kind(kind, model_state, service);
                let response =
                    handle_retrieval_request(task, &retrieval_body(task, model), &state, None);
                assert!(
                    response.status.starts_with(status),
                    "{}: {}",
                    response.status,
                    response.body
                );
                assert!(!response.body.contains("private"), "{}", response.body);
            }
        }
    }

    #[test]
    fn retrieval_request_returns_429_when_the_queue_is_full() {
        let service = Arc::new(RetrievalService {
            result: Ok(vec![1.0]),
        });
        let mut state = state_with_kind(Some(ModelKind::Embedding), ModelState::Ready, service);
        state.admission = Arc::new(RequestAdmission::new(0, 1, Duration::from_secs(1)));
        let _permit = state
            .admission
            .acquire()
            .unwrap_or_else(|response| panic!("{}", response.body));
        let body = retrieval_body(RetrievalTask::Embed, "test-model");
        let response = handle_retrieval_request(RetrievalTask::Embed, &body, &state, None);
        assert_eq!(response.status, "429 Too Many Requests");
    }

    #[test]
    fn oversized_retrieval_bodies_are_rejected_from_their_length() {
        let limits = RuntimeConfig::default().limits;
        let maximum = Some(MAX_RETRIEVAL_BODY_BYTES);
        assert!(
            oversized_upload_response(None, maximum, MAX_RETRIEVAL_BODY_BYTES, &limits).is_none()
        );
        let response =
            oversized_upload_response(None, maximum, MAX_RETRIEVAL_BODY_BYTES + 1, &limits)
                .unwrap();
        assert_eq!(error_body(&response)["code"], "REQUEST_TOO_LARGE");
    }

    #[test]
    fn standalone_transcription_model_failure_is_a_bad_gateway() {
        let state = state_with_kind(
            Some(ModelKind::SpeechToText),
            ModelState::Ready,
            SpeechService::new(Ok(vec![1])),
        );
        let response = handle_audio_request(
            AudioTask::Transcribe,
            Some(&audio_content_type()),
            &audio_body("test-model", &[]),
            &state,
            None,
        );
        assert_eq!(response.status, "502 Bad Gateway", "{}", response.body);
    }

    #[test]
    fn rejected_upload_is_drained_so_the_client_reads_the_response() {
        let mut config = RuntimeConfig::default();
        config.server.port = 0;
        let server = HttpServer::bind(config, RuntimeState::new("model")).unwrap();
        let address = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let server_shutdown = shutdown.clone();
        let server_thread = thread::spawn(move || {
            server
                .serve_until(&server_shutdown, Duration::from_millis(100))
                .unwrap();
        });
        let body = vec![b' '; crate::speech::MAX_SPEECH_BODY_BYTES * 4];
        let mut client = TcpStream::connect(address).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        client
            .write_all(
                format!(
                    "POST /v1/audio/speech HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
                    body.len()
                )
                .as_bytes(),
            )
            .unwrap();
        client.write_all(&body).unwrap();
        let mut response = String::new();
        client.read_to_string(&mut response).unwrap();
        shutdown.store(true, Ordering::Relaxed);
        server_thread.join().unwrap();

        assert!(response.starts_with("HTTP/1.1 413"), "{response:?}");
        assert!(response.contains("REQUEST_TOO_LARGE"));
    }

    fn native_vlm_state(allow_local_image_paths: bool) -> AppState {
        let service = Arc::new(FakeService {
            response: Mutex::new(Some(ChatCompletionResponse {
                request_id: "req-native-vlm".to_string(),
                model: "test-model".to_string(),
                text: "native vlm reply".to_string(),
                finish_reason: "stop".to_string(),
                prompt_tokens: 16,
                completion_tokens: 4,
                ..Default::default()
            })),
        });
        let runtime = RuntimeState::new("test-model");
        let mut status = ModelStatus::new("test-model");
        status.kind = Some(ModelKind::Chat);
        status.supports_images = true;
        status.set_state(ModelState::Ready);
        runtime.set_status(status).unwrap();
        let limits = crate::config::RequestLimits {
            allow_local_image_paths,
            ..Default::default()
        };
        AppState {
            runtime,
            generation: GenerationConfig {
                temperature: 0.7,
                top_p: 0.9,
                max_tokens: 32,
            },
            limits,
            telemetry: crate::config::TelemetryConfig::default(),
            admission: Arc::new(RequestAdmission::new(64, 16, Duration::from_secs(300))),
            model: "test-model".to_string(),
            vlm_model: None,
            transcription_model: None,
            test_backend: Some(service),
        }
    }

    #[test]
    fn native_vlm_accepts_large_base64_data_uri() {
        let state = native_vlm_state(false);
        let large_b64 = "A".repeat(8192);
        let body = serde_json::to_vec(&json!({
            "model": "test-model",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe"},
                        {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{large_b64}")}}
                    ]
                }
            ],
            "max_tokens": 16
        }))
        .unwrap();

        let response =
            response_for_request("POST /v1/chat/completions HTTP/1.1\r\n", &body, &state);
        assert_eq!(response.status, "200 OK", "{}", response.body);
        assert!(response.body.contains("native vlm reply"));
    }

    #[test]
    fn native_vlm_rejects_remote_https_url_and_unopted_local_path() {
        let state = native_vlm_state(false);
        let remote_body = serde_json::to_vec(&json!({
            "model": "test-model",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "https://example.com/screen.png"}}
                    ]
                }
            ],
            "max_tokens": 16
        }))
        .unwrap();
        let remote_response = response_for_request(
            "POST /v1/chat/completions HTTP/1.1\r\n",
            &remote_body,
            &state,
        );
        assert_eq!(remote_response.status, "400 Bad Request");
        assert!(remote_response.body.contains("\"INVALID_IMAGE_URL\""));

        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("native_vlm_optin_{unique}.ppm"));
        std::fs::write(&path, "P3\n1 1\n255\n255 0 0\n").unwrap();
        let local_body = serde_json::to_vec(&json!({
            "model": "test-model",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": path.to_string_lossy()}}
                    ]
                }
            ],
            "max_tokens": 16
        }))
        .unwrap();
        let denied = response_for_request(
            "POST /v1/chat/completions HTTP/1.1\r\n",
            &local_body,
            &state,
        );
        assert_eq!(denied.status, "400 Bad Request");
        assert!(denied.body.contains("\"INVALID_IMAGE_URL\""));

        let opt_in_state = native_vlm_state(true);
        let allowed = response_for_request(
            "POST /v1/chat/completions HTTP/1.1\r\n",
            &local_body,
            &opt_in_state,
        );
        assert_eq!(allowed.status, "200 OK", "{}", allowed.body);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn chat_completion_enforces_max_chat_body_bytes() {
        let limits = crate::config::RequestLimits {
            max_chat_body_bytes: 128,
            ..Default::default()
        };
        let oversized =
            oversized_upload_response(None, Some(limits.max_chat_body_bytes), 256, &limits);
        let response = oversized.expect("oversized chat body should be rejected");
        assert_eq!(response.status, "413 Payload Too Large");
        assert!(response.body.contains("REQUEST_TOO_LARGE"));
    }

    struct FakeWorldService {
        invalid_plan: bool,
    }

    impl ChatCompletionService for FakeWorldService {
        fn complete(
            &self,
            _request: ChatCompletionRequest,
        ) -> Result<ChatCompletionResponse, GatewayError> {
            Err(GatewayError::Protocol("unused".to_string()))
        }

        fn world_encode(
            &self,
            request: WorldEncodeRequest,
        ) -> Result<WorldEncodeResponse, GatewayError> {
            let bytes: Vec<u8> = [0.5f32, -0.25f32]
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            Ok(WorldEncodeResponse {
                request_id: request.request_id,
                model: request.model,
                architecture: "vjepa2-ac".to_string(),
                mode: "image".to_string(),
                grid: [1, 16, 16],
                shape: vec![2],
                latent_base64: crate::audio::base64_encode(&bytes),
                frames: request.frames_base64.len() as u32,
                tokens: 256,
                preprocess_latency_ms: Some(2),
                encode_latency_ms: Some(9),
            })
        }

        fn world_predict(
            &self,
            request: WorldPredictRequest,
        ) -> Result<WorldPredictResponse, GatewayError> {
            let bytes: Vec<u8> = [1.0f32, 0.25f32]
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            Ok(WorldPredictResponse {
                request_id: request.request_id,
                model: request.model,
                architecture: "vjepa2-ac".to_string(),
                shape: vec![2],
                predicted_latent_base64: crate::audio::base64_encode(&bytes),
                predicted_states: vec![vec![0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5]],
                energy: Some(0.125),
                frames: request.frames_base64.len() as u32,
                steps: request.actions.len().max(1) as u32,
                encode_latency_ms: Some(5),
                predict_latency_ms: Some(11),
            })
        }

        fn world_plan(&self, request: WorldPlanRequest) -> Result<WorldPlanResponse, GatewayError> {
            if self.invalid_plan {
                return Err(GatewayError::InvalidRequest(
                    "this world model does not support action-conditioned planning".to_string(),
                ));
            }
            Ok(WorldPlanResponse {
                request_id: request.request_id,
                model: request.model,
                architecture: "vjepa2-ac".to_string(),
                actions: vec![vec![0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
                predicted_states: vec![vec![0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
                energy: 0.05,
                encode_latency_ms: Some(8),
                plan_latency_ms: Some(40),
            })
        }
    }

    #[test]
    fn world_model_instance_serves_world_routes_and_refuses_others() {
        let state = state_with_kind(
            Some(ModelKind::WorldModel),
            ModelState::Ready,
            Arc::new(FakeWorldService {
                invalid_plan: false,
            }),
        );

        let encode_body = serde_json::to_vec(&json!({
            "model": "test-model",
            "frames": ["AAAA"]
        }))
        .unwrap();
        let encode = handle_world_model_request(WorldTask::Encode, &encode_body, &state, None);
        assert_eq!(encode.status, "200 OK", "{}", encode.body);
        let parsed: Value = serde_json::from_str(&encode.body).unwrap();
        assert_eq!(parsed["object"], "world.encoding");
        assert_eq!(parsed["latent"], json!([0.5, -0.25]));

        let predict_body = serde_json::to_vec(&json!({
            "model": "test-model",
            "frames": ["AAAA"],
            "states": [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5]],
            "actions": [[0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]
        }))
        .unwrap();
        let predict = handle_world_model_request(WorldTask::Predict, &predict_body, &state, None);
        assert_eq!(predict.status, "200 OK", "{}", predict.body);
        let parsed: Value = serde_json::from_str(&predict.body).unwrap();
        assert_eq!(parsed["object"], "world.prediction");
        assert_eq!(parsed["energy"], 0.125);

        let plan_body = serde_json::to_vec(&json!({
            "model": "test-model",
            "frames": ["AAAA"],
            "goal_frames": ["BBBB"],
            "state": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        }))
        .unwrap();
        let plan = handle_world_model_request(WorldTask::Plan, &plan_body, &state, None);
        assert_eq!(plan.status, "200 OK", "{}", plan.body);
        let parsed: Value = serde_json::from_str(&plan.body).unwrap();
        assert_eq!(parsed["object"], "world.plan");
        assert_eq!(parsed["usage"]["horizon"], 1);

        let chat = handle_chat_completion(b"{}", &state, None);
        assert_eq!(chat.status, "404 Not Found");
        assert_eq!(error_body(&chat)["code"], "ENDPOINT_NOT_SERVED");

        let chat_state = state_with_kind(
            Some(ModelKind::Chat),
            ModelState::Ready,
            Arc::new(FakeWorldService {
                invalid_plan: false,
            }),
        );
        let refused =
            handle_world_model_request(WorldTask::Encode, &encode_body, &chat_state, None);
        assert_eq!(refused.status, "404 Not Found");
        assert_eq!(error_body(&refused)["code"], "ENDPOINT_NOT_SERVED");

        let no_plan_state = state_with_kind(
            Some(ModelKind::WorldModel),
            ModelState::Ready,
            Arc::new(FakeWorldService { invalid_plan: true }),
        );
        let rejected =
            handle_world_model_request(WorldTask::Plan, &plan_body, &no_plan_state, None);
        assert_eq!(rejected.status, "400 Bad Request");
        assert_eq!(error_body(&rejected)["code"], "INVALID_REQUEST");

        let loading_state = state_with_kind(
            Some(ModelKind::WorldModel),
            ModelState::LoadingWeights,
            Arc::new(FakeWorldService {
                invalid_plan: false,
            }),
        );
        let not_ready =
            handle_world_model_request(WorldTask::Encode, &encode_body, &loading_state, None);
        assert_eq!(not_ready.status, "503 Service Unavailable");
    }
}
