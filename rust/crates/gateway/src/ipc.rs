use crate::errors::GatewayError;
use crate::telemetry::MetricsRegistry;
use mlx_runtime_protocol::{
    decode_worker_event, encode_gateway_command, BenchmarkResetState, ChatCompletionDelta,
    ChatCompletionRequest, ChatCompletionResponse, EmbeddingRequest, EmbeddingResponse,
    GatewayCommand, ImageRequest, ImageResponse, RerankRequest, RerankResponse, SpeechRequest,
    SpeechResponse, TranscriptionRequest, TranscriptionResponse, WorkerEvent, WorldEncodeRequest,
    WorldEncodeResponse, WorldPlanRequest, WorldPlanResponse, WorldPredictRequest,
    WorldPredictResponse,
};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;

static BENCHMARK_RESET_SEQUENCE: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

enum RoutedWorkerEvent {
    Event(Box<WorkerEvent>),
    Failure(String),
}

fn duration_ms(seconds: f64) -> u64 {
    (seconds.max(0.0) * 1000.0).round() as u64
}

/// A request/response client for Python worker IPC.
pub struct WorkerClient {
    writer: Mutex<UnixStream>,
    inflight: Arc<Mutex<HashMap<String, mpsc::Sender<RoutedWorkerEvent>>>>,
    closed: Arc<AtomicBool>,
    metrics: Arc<MetricsRegistry>,
}

impl WorkerClient {
    /// Creates client from established worker connection.
    pub fn new(stream: UnixStream, metrics: Arc<MetricsRegistry>) -> Result<Self, GatewayError> {
        stream.set_read_timeout(None)?;
        let reader_stream = stream.try_clone()?;
        reader_stream.set_read_timeout(None)?;
        let inflight = Arc::new(Mutex::new(HashMap::new()));
        let closed = Arc::new(AtomicBool::new(false));
        Self::spawn_reader(
            reader_stream,
            Arc::clone(&inflight),
            Arc::clone(&closed),
            Arc::clone(&metrics),
        );

        Ok(Self {
            writer: Mutex::new(stream),
            inflight,
            closed,
            metrics,
        })
    }

    /// Sends non-streaming chat completion request.
    pub fn complete_chat(
        &self,
        request: ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, GatewayError> {
        self.execute_chat(request, false, &mut |_| Ok(()))
    }

    /// Streams chat completion and invokes callback for each delta.
    pub fn stream_chat(
        &self,
        mut request: ChatCompletionRequest,
        on_delta: &mut dyn FnMut(ChatCompletionDelta) -> Result<(), GatewayError>,
    ) -> Result<ChatCompletionResponse, GatewayError> {
        request.stream = true;
        self.execute_chat(request, true, on_delta)
    }

    /// Sends cancellation request for in-flight completion.
    pub fn cancel_chat(&self, request_id: &str) -> Result<(), GatewayError> {
        self.send_command(GatewayCommand::CancelRequest {
            request_id: request_id.to_string(),
        })
    }

    /// Sends an audio transcription or translation request and waits for its result.
    pub fn transcribe(
        &self,
        request: TranscriptionRequest,
    ) -> Result<TranscriptionResponse, GatewayError> {
        let request_id = request.request_id.clone();
        let task = request.task;
        let response = self.request_result(
            &request_id,
            GatewayCommand::Transcription { request },
            |event| match event {
                WorkerEvent::Transcription { response } => Some(response),
                _ => None,
            },
        )?;
        self.record_latencies(
            "mlx-audio",
            "audio",
            &[
                ("audio_decode", response.audio_decode_latency_ms),
                ("audio_inference", response.inference_latency_ms),
            ],
        );
        self.metrics.increment_labeled_counter(
            "mlx_audio_input_ms_by_backend_total",
            &[("backend", "mlx-audio"), ("task", task.as_str())],
            duration_ms(response.duration),
        );
        Ok(response)
    }

    /// Sends a text-to-speech request and waits for the encoded clip.
    pub fn synthesize(&self, request: SpeechRequest) -> Result<SpeechResponse, GatewayError> {
        let request_id = request.request_id.clone();
        let response = self.request_result(
            &request_id,
            GatewayCommand::Speech { request },
            |event| match event {
                WorkerEvent::Speech { response } => Some(response),
                _ => None,
            },
        )?;
        self.record_latencies(
            "mlx-speech",
            "audio",
            &[
                ("speech_inference", response.inference_latency_ms),
                ("speech_encode", response.audio_encode_latency_ms),
            ],
        );
        self.metrics.increment_labeled_counter(
            "mlx_audio_output_ms_by_backend_total",
            &[("backend", "mlx-speech")],
            duration_ms(response.duration),
        );
        Ok(response)
    }

    /// Sends an image request and waits for the encoded images.
    pub fn generate_images(&self, request: ImageRequest) -> Result<ImageResponse, GatewayError> {
        let request_id = request.request_id.clone();
        let response = self.request_result(
            &request_id,
            GatewayCommand::Image { request },
            |event| match event {
                WorkerEvent::Image { response } => Some(response),
                _ => None,
            },
        )?;
        self.record_latencies(
            "mlx-image",
            "image",
            &[
                ("image_text_encode", response.text_encode_latency_ms),
                ("image_denoise", response.denoise_latency_ms),
                ("image_decode", response.decode_latency_ms),
                ("image_encode", response.image_encode_latency_ms),
            ],
        );
        Ok(response)
    }

    /// Sends an embedding request and waits for its vectors.
    pub fn embed(&self, request: EmbeddingRequest) -> Result<EmbeddingResponse, GatewayError> {
        let request_id = request.request_id.clone();
        let response = self.request_result(
            &request_id,
            GatewayCommand::Embedding { request },
            |event| match event {
                WorkerEvent::Embedding { response } => Some(response),
                _ => None,
            },
        )?;
        self.record_latencies(
            "mlx-embedding",
            "text",
            &[
                ("tokenize", response.tokenize_latency_ms),
                ("inference", response.inference_latency_ms),
            ],
        );
        Ok(response)
    }

    /// Sends a rerank request and waits for one score per document.
    pub fn rerank(&self, request: RerankRequest) -> Result<RerankResponse, GatewayError> {
        let request_id = request.request_id.clone();
        let response = self.request_result(
            &request_id,
            GatewayCommand::Rerank { request },
            |event| match event {
                WorkerEvent::Rerank { response } => Some(response),
                _ => None,
            },
        )?;
        self.record_latencies(
            "mlx-rerank",
            "text",
            &[
                ("tokenize", response.tokenize_latency_ms),
                ("inference", response.inference_latency_ms),
            ],
        );
        Ok(response)
    }

    /// Sends a world-model encoding request and waits for latent features.
    pub fn world_encode(
        &self,
        request: WorldEncodeRequest,
    ) -> Result<WorldEncodeResponse, GatewayError> {
        let request_id = request.request_id.clone();
        let response = self.request_result(
            &request_id,
            GatewayCommand::WorldEncode { request },
            |event| match event {
                WorkerEvent::WorldEncode { response } => Some(response),
                _ => None,
            },
        )?;
        self.record_latencies(
            "mlx-world-model",
            "world",
            &[
                ("world_preprocess", response.preprocess_latency_ms),
                ("world_encode", response.encode_latency_ms),
            ],
        );
        Ok(response)
    }

    /// Sends a world-model prediction request and waits for predicted latents.
    pub fn world_predict(
        &self,
        request: WorldPredictRequest,
    ) -> Result<WorldPredictResponse, GatewayError> {
        let request_id = request.request_id.clone();
        let response = self.request_result(
            &request_id,
            GatewayCommand::WorldPredict { request },
            |event| match event {
                WorkerEvent::WorldPredict { response } => Some(response),
                _ => None,
            },
        )?;
        self.record_latencies(
            "mlx-world-model",
            "world",
            &[
                ("world_encode", response.encode_latency_ms),
                ("world_predict", response.predict_latency_ms),
            ],
        );
        Ok(response)
    }

    /// Sends a world-model planning request and waits for the planned trajectory.
    pub fn world_plan(&self, request: WorldPlanRequest) -> Result<WorldPlanResponse, GatewayError> {
        let request_id = request.request_id.clone();
        let response = self.request_result(
            &request_id,
            GatewayCommand::WorldPlan { request },
            |event| match event {
                WorkerEvent::WorldPlan { response } => Some(response),
                _ => None,
            },
        )?;
        self.record_latencies(
            "mlx-world-model",
            "world",
            &[
                ("world_encode", response.encode_latency_ms),
                ("world_plan", response.plan_latency_ms),
            ],
        );
        Ok(response)
    }

    /// Sends one command and waits for the event `select` accepts.
    fn request_result<T>(
        &self,
        request_id: &str,
        command: GatewayCommand,
        select: impl Fn(WorkerEvent) -> Option<T>,
    ) -> Result<T, GatewayError> {
        let (sender, receiver) = mpsc::channel();
        self.register_request(request_id, sender)?;
        if let Err(error) = self.send_command(command) {
            self.unregister_request(request_id);
            return Err(error);
        }
        let roundtrip_started = std::time::Instant::now();
        let result = loop {
            match receiver.recv() {
                Ok(RoutedWorkerEvent::Event(event)) => match *event {
                    WorkerEvent::Error { code, message, .. } => {
                        break Err(if code == "INVALID_REQUEST" {
                            GatewayError::InvalidRequest(message)
                        } else {
                            GatewayError::Protocol(message)
                        });
                    }
                    event => {
                        if let Some(response) = select(event) {
                            self.metrics.record_ipc_roundtrip_latency_ms(
                                roundtrip_started.elapsed().as_millis() as u64,
                            );
                            break Ok(response);
                        }
                    }
                },
                Ok(RoutedWorkerEvent::Failure(message)) => {
                    break Err(GatewayError::Protocol(message));
                }
                Err(_) => {
                    break Err(GatewayError::Protocol(
                        "worker closed the inference socket".to_string(),
                    ));
                }
            }
        };
        self.unregister_request(request_id);
        result
    }

    fn record_latencies(&self, backend: &str, modality: &str, latencies: &[(&str, Option<u32>)]) {
        for (kind, value) in latencies {
            if let Some(value) = value {
                self.metrics.set_labeled_gauge(
                    "mlx_latency_by_backend_ms",
                    &[("backend", backend), ("modality", modality), ("kind", kind)],
                    u64::from(*value),
                );
            }
        }
    }

    /// Reset idle worker cache and benchmark-counter state.
    pub fn benchmark_reset(
        &self,
        clear_cache: bool,
        reset_counters: bool,
    ) -> Result<BenchmarkResetState, GatewayError> {
        let sequence = BENCHMARK_RESET_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let request_id = format!("benchmark-reset-{}-{sequence}", std::process::id());
        let (sender, receiver) = mpsc::channel();
        self.register_request(&request_id, sender)?;
        if let Err(error) = self.send_command(GatewayCommand::BenchmarkReset {
            request_id: request_id.clone(),
            clear_cache,
            reset_counters,
        }) {
            self.unregister_request(&request_id);
            return Err(error);
        }

        loop {
            match receiver.recv() {
                Ok(RoutedWorkerEvent::Failure(message)) => {
                    self.unregister_request(&request_id);
                    return Err(GatewayError::Protocol(message));
                }
                Ok(RoutedWorkerEvent::Event(event)) => match *event {
                    WorkerEvent::BenchmarkReset { state } if state.request_id == request_id => {
                        self.unregister_request(&request_id);
                        return Ok(state);
                    }
                    WorkerEvent::Error {
                        code,
                        request_id: response_id,
                        message,
                    } if response_id == request_id => {
                        self.unregister_request(&request_id);
                        return if code == "BENCHMARK_BUSY" {
                            Err(GatewayError::BenchmarkBusy(message))
                        } else {
                            Err(GatewayError::Protocol(message))
                        };
                    }
                    _ => continue,
                },
                Err(_) => {
                    self.unregister_request(&request_id);
                    return Err(GatewayError::Protocol(
                        "worker closed the inference socket".to_string(),
                    ));
                }
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Relaxed)
    }

    fn execute_chat(
        &self,
        request: ChatCompletionRequest,
        stream: bool,
        on_delta: &mut dyn FnMut(ChatCompletionDelta) -> Result<(), GatewayError>,
    ) -> Result<ChatCompletionResponse, GatewayError> {
        let request_id = request.request_id.clone();
        let (sender, receiver) = mpsc::channel();
        self.register_request(&request_id, sender)?;
        self.send_command(GatewayCommand::ChatCompletion { request })?;
        let roundtrip_started = std::time::Instant::now();

        loop {
            match receiver.recv() {
                Ok(RoutedWorkerEvent::Failure(message)) => {
                    self.unregister_request(&request_id);
                    return Err(GatewayError::Protocol(message));
                }
                Ok(RoutedWorkerEvent::Event(event)) => match *event {
                    WorkerEvent::SchedulerMetrics { .. } => continue,
                    WorkerEvent::BenchmarkReset { .. } => continue,
                    WorkerEvent::Transcription { .. }
                    | WorkerEvent::Speech { .. }
                    | WorkerEvent::Image { .. }
                    | WorkerEvent::Embedding { .. }
                    | WorkerEvent::Rerank { .. }
                    | WorkerEvent::WorldEncode { .. }
                    | WorkerEvent::WorldPredict { .. }
                    | WorkerEvent::WorldPlan { .. } => continue,
                    WorkerEvent::ChatCompletionDelta { delta } => {
                        if !stream {
                            self.unregister_request(&request_id);
                            return Err(GatewayError::Protocol(
                                "received unexpected stream delta".to_string(),
                            ));
                        }
                        if let Err(err) = on_delta(delta) {
                            self.unregister_request(&request_id);
                            return Err(err);
                        }
                    }
                    WorkerEvent::ChatCompletion {
                        response,
                        image_count,
                        image_preprocess_latency_ms,
                        prompt_template_latency_ms,
                        prompt_cache_hit,
                        cached_tokens,
                        prompt_cache_bytes,
                        active_batch_cache_bytes,
                        prompt_batch_size,
                        decode_batch_size,
                        configured_prompt_batch_size,
                        configured_decode_batch_size,
                        backend,
                        modality,
                        apc_mode,
                        scheduler_stage,
                        cancellation_stage,
                        queue_time_ms,
                        gateway_queue_wait_ms,
                        scheduler_queue_wait_ms,
                        prefill_time_ms,
                        ttft_ms,
                        decode_time_ms,
                        completion_time_ms,
                        scheduler_tick_latency_ms,
                        cancellation_latency_ms,
                        arbitration_delay_ms,
                        worker_cancellation_count,
                        worker_error_count,
                        vision_feature_cache_hit,
                        vision_feature_cache_bytes,
                        vision_feature_cache_entries,
                        vision_feature_cache_evictions,
                        vision_encoder_latency_ms,
                        embedding_latency_ms,
                        prompt_cache_entries,
                        prompt_cache_evictions,
                        peak_memory_bytes,
                        image_width: _,
                        image_height: _,
                    } => {
                        if response.request_id != request_id {
                            continue;
                        }
                        let backend = backend.as_deref().unwrap_or("unknown");
                        let modality = modality.as_deref().unwrap_or(backend);
                        self.metrics.record_ipc_roundtrip_latency_ms(
                            roundtrip_started.elapsed().as_millis() as u64,
                        );
                        if let Some(count) = image_count {
                            self.metrics.increment_labeled_counter(
                                "mlx_vlm_image_count_by_backend_total",
                                &[("backend", backend), ("modality", modality)],
                                count as u64,
                            );
                        }
                        if let Some(value_ms) = image_preprocess_latency_ms {
                            self.metrics
                                .record_vlm_image_preprocess_latency_ms(value_ms as u64);
                            self.metrics.set_labeled_gauge(
                                "mlx_vlm_image_preprocess_latency_by_backend_ms",
                                &[("backend", backend), ("modality", modality)],
                                value_ms as u64,
                            );
                        }
                        if let Some(value_ms) = prompt_template_latency_ms {
                            self.metrics
                                .record_vlm_prompt_template_latency_ms(value_ms as u64);
                            self.metrics.set_labeled_gauge(
                                "mlx_vlm_prompt_template_latency_by_backend_ms",
                                &[("backend", backend), ("modality", modality)],
                                value_ms as u64,
                            );
                        }
                        if let Some(hit) = prompt_cache_hit {
                            self.metrics.record_prompt_cache_hit(hit);
                            self.metrics.increment_labeled_counter(
                                if hit {
                                    "mlx_cache_hits_by_backend_total"
                                } else {
                                    "mlx_cache_misses_by_backend_total"
                                },
                                &[
                                    ("backend", backend),
                                    ("modality", modality),
                                    ("cache_family", "prompt_kv"),
                                ],
                                1,
                            );
                        }
                        if let Some(tokens) = cached_tokens {
                            self.metrics.add_prompt_cache_cached_tokens(tokens as u64);
                            self.metrics.increment_labeled_counter(
                                "mlx_cached_tokens_by_backend_total",
                                &[("backend", backend), ("modality", modality)],
                                tokens as u64,
                            );
                        }
                        if let Some(bytes) = prompt_cache_bytes {
                            self.metrics.set_prompt_cache_bytes(bytes);
                            self.metrics.set_labeled_gauge(
                                "mlx_cache_bytes_by_backend",
                                &[
                                    ("backend", backend),
                                    ("modality", modality),
                                    ("cache_family", "prompt_kv"),
                                ],
                                bytes,
                            );
                        }
                        if let Some(entries) = prompt_cache_entries {
                            self.metrics.set_labeled_gauge(
                                "mlx_cache_entries_by_backend",
                                &[
                                    ("backend", backend),
                                    ("modality", modality),
                                    ("cache_family", "prompt_kv"),
                                ],
                                entries as u64,
                            );
                        }
                        if let Some(evictions) = prompt_cache_evictions {
                            self.metrics.increment_labeled_counter(
                                "mlx_cache_evictions_by_backend_total",
                                &[
                                    ("backend", backend),
                                    ("modality", modality),
                                    ("cache_family", "prompt_kv"),
                                ],
                                evictions as u64,
                            );
                        }
                        if let Some(bytes) = active_batch_cache_bytes {
                            self.metrics.set_active_batch_cache_bytes(bytes);
                            self.metrics.set_labeled_gauge(
                                "mlx_cache_bytes_by_backend",
                                &[
                                    ("backend", backend),
                                    ("modality", modality),
                                    ("cache_family", "active_batch"),
                                ],
                                bytes,
                            );
                        }
                        if let Some(size) = prompt_batch_size {
                            self.metrics.set_prompt_batch_size(size as u64);
                            self.metrics.set_labeled_gauge(
                                "mlx_batch_size_by_backend",
                                &[
                                    ("backend", backend),
                                    ("modality", modality),
                                    ("stage", "prompt"),
                                ],
                                size as u64,
                            );
                        }
                        if let Some(size) = decode_batch_size {
                            self.metrics.set_decode_batch_size(size as u64);
                            self.metrics.set_labeled_gauge(
                                "mlx_batch_size_by_backend",
                                &[
                                    ("backend", backend),
                                    ("modality", modality),
                                    ("stage", "decode"),
                                ],
                                size as u64,
                            );
                        }
                        if let Some(size) = configured_prompt_batch_size {
                            self.metrics.set_labeled_gauge(
                                "mlx_batch_size_by_backend",
                                &[
                                    ("backend", backend),
                                    ("modality", modality),
                                    ("stage", "configured_prompt"),
                                ],
                                size as u64,
                            );
                        }
                        if let Some(size) = configured_decode_batch_size {
                            self.metrics.set_labeled_gauge(
                                "mlx_batch_size_by_backend",
                                &[
                                    ("backend", backend),
                                    ("modality", modality),
                                    ("stage", "configured_decode"),
                                ],
                                size as u64,
                            );
                        }
                        if let Some(stage) = scheduler_stage.as_deref() {
                            self.metrics.increment_labeled_counter(
                                "mlx_requests_by_backend_stage_total",
                                &[
                                    ("backend", backend),
                                    ("modality", modality),
                                    ("stage", stage),
                                ],
                                1,
                            );
                        }
                        if let Some(stage) = cancellation_stage.as_deref() {
                            self.metrics.increment_labeled_counter(
                                "mlx_requests_by_backend_stage_total",
                                &[
                                    ("backend", backend),
                                    ("modality", modality),
                                    ("stage", stage),
                                ],
                                1,
                            );
                        }
                        if let Some(value_ms) = queue_time_ms {
                            self.metrics.set_labeled_gauge(
                                "mlx_latency_by_backend_ms",
                                &[
                                    ("backend", backend),
                                    ("modality", modality),
                                    ("kind", "queue"),
                                ],
                                value_ms as u64,
                            );
                        }
                        if let Some(value_ms) = gateway_queue_wait_ms {
                            self.metrics.set_labeled_gauge(
                                "mlx_latency_by_backend_ms",
                                &[
                                    ("backend", backend),
                                    ("modality", modality),
                                    ("kind", "gateway_queue"),
                                ],
                                value_ms as u64,
                            );
                        }
                        if let Some(value_ms) = scheduler_queue_wait_ms {
                            self.metrics.set_labeled_gauge(
                                "mlx_latency_by_backend_ms",
                                &[
                                    ("backend", backend),
                                    ("modality", modality),
                                    ("kind", "scheduler_queue"),
                                ],
                                value_ms as u64,
                            );
                        }
                        if let Some(value_ms) = prefill_time_ms {
                            self.metrics.set_labeled_gauge(
                                "mlx_latency_by_backend_ms",
                                &[
                                    ("backend", backend),
                                    ("modality", modality),
                                    ("kind", "prefill"),
                                ],
                                value_ms as u64,
                            );
                        }
                        if let Some(value_ms) = ttft_ms {
                            self.metrics.set_labeled_gauge(
                                "mlx_latency_by_backend_ms",
                                &[
                                    ("backend", backend),
                                    ("modality", modality),
                                    ("kind", "ttft"),
                                ],
                                value_ms as u64,
                            );
                        }
                        if let Some(value_ms) = decode_time_ms {
                            self.metrics.set_labeled_gauge(
                                "mlx_latency_by_backend_ms",
                                &[
                                    ("backend", backend),
                                    ("modality", modality),
                                    ("kind", "decode"),
                                ],
                                value_ms as u64,
                            );
                        }
                        if let Some(value_ms) = completion_time_ms {
                            self.metrics.set_labeled_gauge(
                                "mlx_latency_by_backend_ms",
                                &[
                                    ("backend", backend),
                                    ("modality", modality),
                                    ("kind", "completion"),
                                ],
                                value_ms as u64,
                            );
                        }
                        if let Some(value_ms) = scheduler_tick_latency_ms {
                            self.metrics.set_labeled_gauge(
                                "mlx_scheduler_tick_latency_by_backend_ms",
                                &[("backend", backend), ("modality", modality)],
                                value_ms as u64,
                            );
                        }
                        if let Some(value_ms) = cancellation_latency_ms {
                            self.metrics.set_labeled_gauge(
                                "mlx_latency_by_backend_ms",
                                &[
                                    ("backend", backend),
                                    ("modality", modality),
                                    ("kind", "cancellation"),
                                ],
                                value_ms as u64,
                            );
                        }
                        if let Some(value_ms) = arbitration_delay_ms {
                            self.metrics.set_labeled_gauge(
                                "mlx_arbitration_delay_by_backend_ms",
                                &[("backend", backend), ("modality", modality)],
                                value_ms as u64,
                            );
                        }
                        if let Some(value) = worker_cancellation_count {
                            self.metrics.increment_labeled_counter(
                                "mlx_worker_cancellations_by_backend_total",
                                &[("backend", backend), ("modality", modality)],
                                value as u64,
                            );
                        }
                        if let Some(value) = worker_error_count {
                            self.metrics.increment_labeled_counter(
                                "mlx_worker_errors_by_backend_total",
                                &[("backend", backend), ("modality", modality)],
                                value as u64,
                            );
                        }
                        if let Some(hit) = vision_feature_cache_hit {
                            self.metrics.increment_labeled_counter(
                                if hit {
                                    "mlx_cache_hits_by_backend_total"
                                } else {
                                    "mlx_cache_misses_by_backend_total"
                                },
                                &[
                                    ("backend", backend),
                                    ("modality", modality),
                                    ("cache_family", "vision_feature"),
                                ],
                                1,
                            );
                        }
                        if let Some(bytes) = vision_feature_cache_bytes {
                            self.metrics.set_labeled_gauge(
                                "mlx_cache_bytes_by_backend",
                                &[
                                    ("backend", backend),
                                    ("modality", modality),
                                    ("cache_family", "vision_feature"),
                                ],
                                bytes,
                            );
                        }
                        if let Some(entries) = vision_feature_cache_entries {
                            self.metrics.set_labeled_gauge(
                                "mlx_cache_entries_by_backend",
                                &[
                                    ("backend", backend),
                                    ("modality", modality),
                                    ("cache_family", "vision_feature"),
                                ],
                                entries as u64,
                            );
                        }
                        if let Some(evictions) = vision_feature_cache_evictions {
                            self.metrics.increment_labeled_counter(
                                "mlx_cache_evictions_by_backend_total",
                                &[
                                    ("backend", backend),
                                    ("modality", modality),
                                    ("cache_family", "vision_feature"),
                                ],
                                evictions as u64,
                            );
                        }
                        if let Some(value_ms) = vision_encoder_latency_ms {
                            self.metrics.set_labeled_gauge(
                                "mlx_latency_by_backend_ms",
                                &[
                                    ("backend", backend),
                                    ("modality", modality),
                                    ("kind", "vision_encoder"),
                                ],
                                value_ms as u64,
                            );
                        }
                        if let Some(value_ms) = embedding_latency_ms {
                            self.metrics.set_labeled_gauge(
                                "mlx_latency_by_backend_ms",
                                &[
                                    ("backend", backend),
                                    ("modality", modality),
                                    ("kind", "embedding"),
                                ],
                                value_ms as u64,
                            );
                        }
                        if let Some(value) = peak_memory_bytes {
                            self.metrics.set_labeled_gauge(
                                "mlx_peak_memory_by_backend_bytes",
                                &[("backend", backend), ("modality", modality)],
                                value,
                            );
                        }
                        if let Some(parser) = response.tool_parser.as_deref() {
                            let labels = [
                                ("backend", backend),
                                ("modality", modality),
                                ("parser", parser),
                            ];
                            self.metrics.increment_labeled_counter(
                                "mlx_tool_calls_total",
                                &labels,
                                response.tool_calls.len() as u64,
                            );
                            self.metrics.increment_labeled_counter(
                                "mlx_tool_call_parse_failures_total",
                                &labels,
                                response.tool_parse_failures.unwrap_or(0).into(),
                            );
                        }
                        if let Some(mode) = apc_mode.as_deref() {
                            self.metrics.set_labeled_gauge(
                                "mlx_apc_mode_by_backend",
                                &[("backend", backend), ("modality", modality), ("mode", mode)],
                                1,
                            );
                        }
                        self.unregister_request(&request_id);
                        return Ok(response);
                    }
                    WorkerEvent::Error {
                        code,
                        request_id: rid,
                        message,
                    } => {
                        if rid != request_id {
                            continue;
                        }
                        self.unregister_request(&request_id);
                        return Err(match code.as_str() {
                            "INVALID_REQUEST" => GatewayError::InvalidRequest(message),
                            "TOOLS_NOT_SUPPORTED" => GatewayError::ToolsNotSupported(message),
                            _ => GatewayError::Protocol(message),
                        });
                    }
                },
                Err(_) => {
                    self.unregister_request(&request_id);
                    return Err(GatewayError::Protocol(
                        "worker closed the inference socket".to_string(),
                    ));
                }
            }
        }
    }

    fn send_command(&self, command: GatewayCommand) -> Result<(), GatewayError> {
        let encoded = encode_gateway_command(&command)
            .map_err(|err| GatewayError::Protocol(format!("encode command failed: {err}")))?;
        let mut writer = self
            .writer
            .lock()
            .map_err(|_| GatewayError::Protocol("worker writer lock poisoned".to_string()))?;
        writeln!(writer, "{encoded}")?;
        writer.flush()?;
        self.metrics.increment_ipc_messages_sent_total();
        Ok(())
    }

    fn register_request(
        &self,
        request_id: &str,
        sender: mpsc::Sender<RoutedWorkerEvent>,
    ) -> Result<(), GatewayError> {
        if self.closed.load(Ordering::Relaxed) {
            return Err(GatewayError::Protocol(
                "worker closed the inference socket".to_string(),
            ));
        }

        let mut guard = self
            .inflight
            .lock()
            .map_err(|_| GatewayError::Protocol("worker inflight lock poisoned".to_string()))?;
        guard.insert(request_id.to_string(), sender);
        Ok(())
    }

    fn unregister_request(&self, request_id: &str) {
        if let Ok(mut guard) = self.inflight.lock() {
            guard.remove(request_id);
        }
    }

    fn spawn_reader(
        reader_stream: UnixStream,
        inflight: Arc<Mutex<HashMap<String, mpsc::Sender<RoutedWorkerEvent>>>>,
        closed: Arc<AtomicBool>,
        metrics: Arc<MetricsRegistry>,
    ) {
        thread::spawn(move || {
            let mut reader = BufReader::new(reader_stream);
            loop {
                let mut line = String::new();
                let bytes = match reader.read_line(&mut line) {
                    Ok(bytes) => bytes,
                    Err(err) => {
                        Self::fail_all(&inflight, format!("worker read failed: {err}"));
                        closed.store(true, Ordering::Relaxed);
                        return;
                    }
                };

                if bytes == 0 {
                    Self::fail_all(&inflight, "worker closed the inference socket".to_string());
                    closed.store(true, Ordering::Relaxed);
                    return;
                }

                metrics.increment_ipc_messages_received_total();

                let event = match decode_worker_event(&line) {
                    Ok(event) => event,
                    Err(err) => {
                        Self::fail_all(&inflight, format!("decode worker event failed: {err}"));
                        closed.store(true, Ordering::Relaxed);
                        return;
                    }
                };

                if let WorkerEvent::SchedulerMetrics { metrics: scheduler } = &event {
                    metrics.set_labeled_gauge(
                        "mlx_batch_size_by_backend",
                        &[
                            ("backend", scheduler.backend.as_str()),
                            ("modality", scheduler.modality.as_str()),
                            ("stage", scheduler.phase.as_str()),
                        ],
                        scheduler.batch_size as u64,
                    );
                    metrics.set_labeled_gauge(
                        "mlx_scheduled_tokens_by_backend",
                        &[
                            ("backend", scheduler.backend.as_str()),
                            ("modality", scheduler.modality.as_str()),
                            ("phase", scheduler.phase.as_str()),
                        ],
                        scheduler.scheduled_tokens as u64,
                    );
                    metrics.set_labeled_gauge(
                        "mlx_scheduler_requests_by_backend",
                        &[
                            ("backend", scheduler.backend.as_str()),
                            ("modality", scheduler.modality.as_str()),
                            ("state", "waiting"),
                        ],
                        scheduler.waiting_requests as u64,
                    );
                    metrics.set_labeled_gauge(
                        "mlx_scheduler_requests_by_backend",
                        &[
                            ("backend", scheduler.backend.as_str()),
                            ("modality", scheduler.modality.as_str()),
                            ("state", "running"),
                        ],
                        scheduler.running_requests as u64,
                    );
                    metrics.set_labeled_gauge(
                        "mlx_scheduler_tick_latency_by_backend_ms",
                        &[
                            ("backend", scheduler.backend.as_str()),
                            ("modality", scheduler.modality.as_str()),
                        ],
                        scheduler.scheduler_tick_latency_ms as u64,
                    );
                    for (kind, value) in [
                        ("select", scheduler.scheduler_select_ms),
                        ("cache_probe", scheduler.scheduler_cache_probe_ms),
                        ("cache_acquire", scheduler.scheduler_cache_acquire_ms),
                        ("cache_publish", scheduler.scheduler_cache_publish_ms),
                        ("apply", scheduler.scheduler_apply_ms),
                        ("scheduler_queue", scheduler.scheduler_queue_wait_ms),
                        ("cancellation", scheduler.cancellation_latency_ms),
                    ] {
                        if let Some(value) = value {
                            metrics.set_labeled_gauge(
                                "mlx_scheduler_stage_latency_by_backend_ms",
                                &[
                                    ("backend", scheduler.backend.as_str()),
                                    ("modality", scheduler.modality.as_str()),
                                    ("phase", scheduler.phase.as_str()),
                                    (
                                        "forward_mode",
                                        scheduler.forward_mode.as_deref().unwrap_or("unknown"),
                                    ),
                                    ("kind", kind),
                                ],
                                value as u64,
                            );
                        }
                    }
                    if let Some(policy) = scheduler.scheduling_policy.as_deref() {
                        metrics.set_labeled_gauge(
                            "mlx_scheduler_policy_by_backend",
                            &[
                                ("backend", scheduler.backend.as_str()),
                                ("modality", scheduler.modality.as_str()),
                                ("policy", policy),
                            ],
                            1,
                        );
                    }
                    if let Some(mode) = scheduler.execution_mode.as_deref() {
                        metrics.set_labeled_gauge(
                            "mlx_native_execution_mode",
                            &[
                                ("backend", scheduler.backend.as_str()),
                                ("modality", scheduler.modality.as_str()),
                                ("mode", mode),
                            ],
                            1,
                        );
                    }
                    if let Some(value) = scheduler.physical_batch_size {
                        metrics.set_labeled_gauge(
                            "mlx_executor_physical_batch_size_by_backend",
                            &[
                                ("backend", scheduler.backend.as_str()),
                                ("modality", scheduler.modality.as_str()),
                                (
                                    "forward_mode",
                                    scheduler.forward_mode.as_deref().unwrap_or("unknown"),
                                ),
                            ],
                            value as u64,
                        );
                    }
                    if let Some(value) = scheduler.model_forward_count {
                        metrics.set_labeled_gauge(
                            "mlx_executor_model_forward_count_by_backend",
                            &[
                                ("backend", scheduler.backend.as_str()),
                                ("modality", scheduler.modality.as_str()),
                                (
                                    "forward_mode",
                                    scheduler.forward_mode.as_deref().unwrap_or("unknown"),
                                ),
                            ],
                            value as u64,
                        );
                    }
                    for (kind, value) in [
                        ("prepare", scheduler.executor_prepare_ms),
                        ("reserve", scheduler.executor_reserve_ms),
                        ("forward", scheduler.executor_forward_ms),
                        ("sample", scheduler.executor_sample_ms),
                        ("dispatch", scheduler.executor_dispatch_ms),
                        ("eval", scheduler.executor_eval_ms),
                        ("commit", scheduler.executor_commit_ms),
                    ] {
                        if let Some(value) = value {
                            metrics.set_labeled_gauge(
                                "mlx_executor_stage_latency_by_backend_ms",
                                &[
                                    ("backend", scheduler.backend.as_str()),
                                    ("modality", scheduler.modality.as_str()),
                                    (
                                        "forward_mode",
                                        scheduler.forward_mode.as_deref().unwrap_or("unknown"),
                                    ),
                                    ("kind", kind),
                                ],
                                value as u64,
                            );
                        }
                    }
                    for (kind, value) in [
                        ("embedding", scheduler.model_graph_embedding_ms),
                        ("projection", scheduler.model_graph_projection_total_ms),
                        ("attention", scheduler.model_graph_attention_ms),
                        ("mlp", scheduler.model_graph_mlp_total_ms),
                        ("norm", scheduler.model_graph_norm_ms),
                        ("lm_head", scheduler.model_graph_lm_head_ms),
                        ("layer_total", scheduler.model_graph_layer_total_ms),
                    ] {
                        if let Some(value) = value {
                            metrics.set_labeled_gauge(
                                "mlx_model_graph_latency_by_backend_ms",
                                &[
                                    ("backend", scheduler.backend.as_str()),
                                    ("modality", scheduler.modality.as_str()),
                                    (
                                        "forward_mode",
                                        scheduler.forward_mode.as_deref().unwrap_or("unknown"),
                                    ),
                                    ("kind", kind),
                                ],
                                value as u64,
                            );
                        }
                    }
                    if let Some(value) = scheduler.model_graph_worst_layer_ms {
                        metrics.set_labeled_gauge(
                            "mlx_model_graph_worst_layer_by_backend_ms",
                            &[
                                ("backend", scheduler.backend.as_str()),
                                ("modality", scheduler.modality.as_str()),
                                (
                                    "forward_mode",
                                    scheduler.forward_mode.as_deref().unwrap_or("unknown"),
                                ),
                            ],
                            value as u64,
                        );
                    }
                    if let Some(value) = scheduler.model_graph_worst_layer_index {
                        metrics.set_labeled_gauge(
                            "mlx_model_graph_worst_layer_index_by_backend",
                            &[
                                ("backend", scheduler.backend.as_str()),
                                ("modality", scheduler.modality.as_str()),
                                (
                                    "forward_mode",
                                    scheduler.forward_mode.as_deref().unwrap_or("unknown"),
                                ),
                            ],
                            value as u64,
                        );
                    }
                    if let Some(value) = scheduler.total_pages {
                        metrics.set_labeled_gauge(
                            "mlx_kv_cache_pages_by_backend",
                            &[
                                (
                                    "backend",
                                    scheduler.cache_backend.as_deref().unwrap_or("unknown"),
                                ),
                                ("modality", scheduler.modality.as_str()),
                                ("state", "total"),
                            ],
                            value as u64,
                        );
                    }
                    if let Some(value) = scheduler.used_pages {
                        metrics.set_labeled_gauge(
                            "mlx_kv_cache_pages_by_backend",
                            &[
                                (
                                    "backend",
                                    scheduler.cache_backend.as_deref().unwrap_or("unknown"),
                                ),
                                ("modality", scheduler.modality.as_str()),
                                ("state", "used"),
                            ],
                            value as u64,
                        );
                    }
                    if let Some(value) = scheduler.free_pages {
                        metrics.set_labeled_gauge(
                            "mlx_kv_cache_pages_by_backend",
                            &[
                                (
                                    "backend",
                                    scheduler.cache_backend.as_deref().unwrap_or("unknown"),
                                ),
                                ("modality", scheduler.modality.as_str()),
                                ("state", "free"),
                            ],
                            value as u64,
                        );
                    }
                    if let Some(value) = scheduler.pinned_pages {
                        metrics.set_labeled_gauge(
                            "mlx_kv_cache_pages_by_backend",
                            &[
                                (
                                    "backend",
                                    scheduler.cache_backend.as_deref().unwrap_or("unknown"),
                                ),
                                ("modality", scheduler.modality.as_str()),
                                ("state", "pinned"),
                            ],
                            value as u64,
                        );
                    }
                    if let Some(value) = scheduler.internal_fragmentation_tokens {
                        metrics.set_labeled_gauge(
                            "mlx_kv_cache_fragmentation_tokens_by_backend",
                            &[
                                (
                                    "backend",
                                    scheduler.cache_backend.as_deref().unwrap_or("unknown"),
                                ),
                                ("modality", scheduler.modality.as_str()),
                            ],
                            value as u64,
                        );
                    }
                    if let Some(value) = scheduler.active_kv_bytes {
                        metrics.set_labeled_gauge(
                            "mlx_kv_cache_active_bytes_by_backend",
                            &[
                                (
                                    "backend",
                                    scheduler.cache_backend.as_deref().unwrap_or("unknown"),
                                ),
                                ("modality", scheduler.modality.as_str()),
                            ],
                            value,
                        );
                    }
                    if let Some(value) = scheduler.allocation_failures {
                        metrics.set_labeled_gauge(
                            "mlx_kv_cache_allocation_failures_by_backend",
                            &[
                                (
                                    "backend",
                                    scheduler.cache_backend.as_deref().unwrap_or("unknown"),
                                ),
                                ("modality", scheduler.modality.as_str()),
                            ],
                            value,
                        );
                    }
                    if let Some(value) = scheduler.page_size {
                        metrics.set_labeled_gauge(
                            "mlx_kv_cache_page_size_by_backend",
                            &[
                                (
                                    "backend",
                                    scheduler.cache_backend.as_deref().unwrap_or("unknown"),
                                ),
                                ("modality", scheduler.modality.as_str()),
                            ],
                            value as u64,
                        );
                    }
                    if let Some(value) = scheduler.attention_time_ms {
                        metrics.set_labeled_gauge(
                            "mlx_attention_time_by_backend_ms",
                            &[
                                (
                                    "backend",
                                    scheduler.attention_backend.as_deref().unwrap_or("unknown"),
                                ),
                                (
                                    "mode",
                                    scheduler.attention_mode.as_deref().unwrap_or("unknown"),
                                ),
                                ("modality", scheduler.modality.as_str()),
                            ],
                            value as u64,
                        );
                    }
                    let prefix_labels = [
                        ("backend", scheduler.backend.as_str()),
                        ("modality", scheduler.modality.as_str()),
                        (
                            "strategy",
                            scheduler.prefix_strategy.as_deref().unwrap_or("unknown"),
                        ),
                    ];
                    if let Some(value) = scheduler.prefix_queries {
                        metrics.set_labeled_gauge(
                            "mlx_prefix_cache_queries_by_backend",
                            &prefix_labels,
                            value,
                        );
                    }
                    if let Some(value) = scheduler.prefix_hits {
                        metrics.set_labeled_gauge(
                            "mlx_prefix_cache_hits_by_backend",
                            &prefix_labels,
                            value,
                        );
                    }
                    if let Some(value) = scheduler.prefix_misses {
                        metrics.set_labeled_gauge(
                            "mlx_prefix_cache_misses_by_backend",
                            &prefix_labels,
                            value,
                        );
                    }
                    if let Some(value) = scheduler.prefix_reused_tokens {
                        metrics.set_labeled_gauge(
                            "mlx_prefix_cache_reused_tokens_by_backend",
                            &prefix_labels,
                            value,
                        );
                    }
                    if let Some(value) = scheduler.prefix_reused_pages {
                        metrics.set_labeled_gauge(
                            "mlx_prefix_cache_reused_pages_by_backend",
                            &prefix_labels,
                            value,
                        );
                    }
                    if let Some(value) = scheduler.prefix_entries {
                        metrics.set_labeled_gauge(
                            "mlx_prefix_cache_entries_by_backend",
                            &prefix_labels,
                            value,
                        );
                    }
                    if let Some(value) = scheduler.prefix_bytes {
                        metrics.set_labeled_gauge(
                            "mlx_prefix_cache_bytes_by_backend",
                            &prefix_labels,
                            value,
                        );
                    }
                    if let Some(value) = scheduler.prefix_pinned_pages {
                        metrics.set_labeled_gauge(
                            "mlx_prefix_cache_pinned_pages_by_backend",
                            &prefix_labels,
                            value,
                        );
                    }
                    if let Some(value) = scheduler.prefix_collisions_rejected {
                        metrics.set_labeled_gauge(
                            "mlx_prefix_cache_collisions_rejected_by_backend",
                            &prefix_labels,
                            value,
                        );
                    }
                    if let Some(value) = scheduler.prefix_evictions {
                        metrics.set_labeled_gauge(
                            "mlx_prefix_cache_evictions_by_backend",
                            &prefix_labels,
                            value,
                        );
                    }
                    for (kind, value) in [
                        ("nodes", scheduler.radix_nodes),
                        ("splits", scheduler.radix_splits),
                        ("shared_pages", scheduler.radix_shared_pages),
                        ("protected_pages", scheduler.radix_protected_pages),
                        ("evictable_pages", scheduler.radix_evictable_pages),
                        ("tree_depth", scheduler.radix_tree_depth),
                        ("leaf_evictions", scheduler.radix_leaf_evictions),
                    ] {
                        if let Some(value) = value {
                            metrics.set_labeled_gauge(
                                "mlx_radix_cache_by_backend",
                                &[
                                    ("backend", scheduler.backend.as_str()),
                                    ("modality", scheduler.modality.as_str()),
                                    (
                                        "strategy",
                                        scheduler.prefix_strategy.as_deref().unwrap_or("unknown"),
                                    ),
                                    ("kind", kind),
                                ],
                                value,
                            );
                        }
                    }
                    continue;
                }

                let request_id = match &event {
                    WorkerEvent::SchedulerMetrics { .. } => unreachable!(),
                    WorkerEvent::BenchmarkReset { state } => state.request_id.clone(),
                    WorkerEvent::ChatCompletionDelta { delta } => delta.request_id.clone(),
                    WorkerEvent::ChatCompletion { response, .. } => response.request_id.clone(),
                    WorkerEvent::Transcription { response } => response.request_id.clone(),
                    WorkerEvent::Speech { response } => response.request_id.clone(),
                    WorkerEvent::Image { response } => response.request_id.clone(),
                    WorkerEvent::Embedding { response } => response.request_id.clone(),
                    WorkerEvent::Rerank { response } => response.request_id.clone(),
                    WorkerEvent::WorldEncode { response } => response.request_id.clone(),
                    WorkerEvent::WorldPredict { response } => response.request_id.clone(),
                    WorkerEvent::WorldPlan { response } => response.request_id.clone(),
                    WorkerEvent::Error { request_id, .. } => request_id.clone(),
                };

                let sender = match inflight.lock() {
                    Ok(guard) => guard.get(&request_id).cloned(),
                    Err(_) => None,
                };

                if let Some(sender) = sender {
                    let _ = sender.send(RoutedWorkerEvent::Event(Box::new(event)));
                }
            }
        });
    }

    fn fail_all(
        inflight: &Arc<Mutex<HashMap<String, mpsc::Sender<RoutedWorkerEvent>>>>,
        message: String,
    ) {
        if let Ok(mut guard) = inflight.lock() {
            for (_, sender) in guard.drain() {
                let _ = sender.send(RoutedWorkerEvent::Failure(message.clone()));
            }
        }
    }
}

impl Drop for WorkerClient {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::Relaxed);
        if let Ok(writer) = self.writer.lock() {
            let _ = writer.shutdown(std::net::Shutdown::Both);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_runtime_protocol::{
        decode_gateway_command, encode_worker_event, ChatCompletionRequest, ChatCompletionResponse,
        ChatMessage, GatewayCommand, MessageRole, WorkerEvent,
    };
    use std::io::{BufRead, BufReader, Write};
    use std::os::unix::net::UnixStream;
    use std::sync::Arc;

    fn request(request_id: &str) -> ChatCompletionRequest {
        ChatCompletionRequest {
            request_id: request_id.to_string(),
            model: "test-model".to_string(),
            messages: vec![ChatMessage::new(MessageRole::User, "hello")],
            max_tokens: 4,
            temperature: 0.0,
            top_p: 1.0,
            max_prompt_tokens: 16,
            max_completion_tokens: 16,
            max_total_tokens_per_request: 32,
            stop: vec![],
            stream: false,
            tools: None,
            parallel_tool_calls: None,
        }
    }

    #[test]
    fn routes_responses_by_request_id_under_concurrent_load() {
        let (client, server) = UnixStream::pair().unwrap();
        let metrics = Arc::new(MetricsRegistry::new());
        let worker = Arc::new(WorkerClient::new(client, metrics).unwrap());

        let server_thread = std::thread::spawn(move || {
            let mut reader = BufReader::new(server.try_clone().unwrap());
            let mut writer = server;
            let mut request_ids = Vec::new();

            while request_ids.len() < 2 {
                let mut line = String::new();
                let bytes = reader.read_line(&mut line).unwrap();
                assert!(bytes > 0);
                let command = decode_gateway_command(&line).unwrap();
                if let GatewayCommand::ChatCompletion { request } = command {
                    request_ids.push(request.request_id);
                }
            }

            let req_1 = request_ids
                .iter()
                .find(|request_id| request_id.as_str() == "req-1")
                .cloned()
                .unwrap();
            let req_2 = request_ids
                .iter()
                .find(|request_id| request_id.as_str() == "req-2")
                .cloned()
                .unwrap();

            let events = [
                WorkerEvent::ChatCompletion {
                    response: ChatCompletionResponse {
                        request_id: req_2,
                        model: "test-model".to_string(),
                        text: "second".to_string(),
                        finish_reason: "stop".to_string(),
                        prompt_tokens: 4,
                        completion_tokens: 1,
                        ..Default::default()
                    },
                    image_count: None,
                    image_preprocess_latency_ms: None,
                    prompt_template_latency_ms: None,
                    prompt_cache_hit: None,
                    cached_tokens: None,
                    prompt_cache_bytes: None,
                    active_batch_cache_bytes: None,
                    prompt_batch_size: None,
                    decode_batch_size: None,
                    configured_prompt_batch_size: None,
                    configured_decode_batch_size: None,
                    backend: None,
                    modality: None,
                    apc_mode: None,
                    scheduler_stage: None,
                    cancellation_stage: None,
                    queue_time_ms: None,
                    gateway_queue_wait_ms: None,
                    scheduler_queue_wait_ms: None,
                    prefill_time_ms: None,
                    ttft_ms: None,
                    decode_time_ms: None,
                    completion_time_ms: None,
                    scheduler_tick_latency_ms: None,
                    cancellation_latency_ms: None,
                    arbitration_delay_ms: None,
                    worker_cancellation_count: None,
                    worker_error_count: None,
                    vision_feature_cache_hit: None,
                    vision_feature_cache_bytes: None,
                    vision_feature_cache_entries: None,
                    vision_feature_cache_evictions: None,
                    vision_encoder_latency_ms: None,
                    embedding_latency_ms: None,
                    prompt_cache_entries: None,
                    prompt_cache_evictions: None,
                    peak_memory_bytes: None,
                    image_width: None,
                    image_height: None,
                },
                WorkerEvent::ChatCompletion {
                    response: ChatCompletionResponse {
                        request_id: req_1,
                        model: "test-model".to_string(),
                        text: "first".to_string(),
                        finish_reason: "stop".to_string(),
                        prompt_tokens: 4,
                        completion_tokens: 1,
                        ..Default::default()
                    },
                    image_count: None,
                    image_preprocess_latency_ms: None,
                    prompt_template_latency_ms: None,
                    prompt_cache_hit: None,
                    cached_tokens: None,
                    prompt_cache_bytes: None,
                    active_batch_cache_bytes: None,
                    prompt_batch_size: None,
                    decode_batch_size: None,
                    configured_prompt_batch_size: None,
                    configured_decode_batch_size: None,
                    backend: None,
                    modality: None,
                    apc_mode: None,
                    scheduler_stage: None,
                    cancellation_stage: None,
                    queue_time_ms: None,
                    gateway_queue_wait_ms: None,
                    scheduler_queue_wait_ms: None,
                    prefill_time_ms: None,
                    ttft_ms: None,
                    decode_time_ms: None,
                    completion_time_ms: None,
                    scheduler_tick_latency_ms: None,
                    cancellation_latency_ms: None,
                    arbitration_delay_ms: None,
                    worker_cancellation_count: None,
                    worker_error_count: None,
                    vision_feature_cache_hit: None,
                    vision_feature_cache_bytes: None,
                    vision_feature_cache_entries: None,
                    vision_feature_cache_evictions: None,
                    vision_encoder_latency_ms: None,
                    embedding_latency_ms: None,
                    prompt_cache_entries: None,
                    prompt_cache_evictions: None,
                    peak_memory_bytes: None,
                    image_width: None,
                    image_height: None,
                },
            ];

            for event in events {
                let encoded = encode_worker_event(&event).unwrap();
                writeln!(writer, "{encoded}").unwrap();
                writer.flush().unwrap();
            }
        });

        let worker_a = Arc::clone(&worker);
        let first = std::thread::spawn(move || worker_a.complete_chat(request("req-1")));
        let worker_b = Arc::clone(&worker);
        let second = std::thread::spawn(move || worker_b.complete_chat(request("req-2")));

        let first = first.join().unwrap().unwrap();
        let second = second.join().unwrap().unwrap();
        server_thread.join().unwrap();

        assert_eq!(first.request_id, "req-1");
        assert_eq!(first.text, "first");
        assert_eq!(second.request_id, "req-2");
        assert_eq!(second.text, "second");
    }

    #[test]
    fn transcription_routes_result_and_worker_errors_by_request_id() {
        use mlx_runtime_protocol::{AudioTask, TranscriptionRequest, TranscriptionResponse};

        let (client, server) = UnixStream::pair().unwrap();
        let metrics = Arc::new(MetricsRegistry::new());
        let worker = Arc::new(WorkerClient::new(client, metrics.clone()).unwrap());
        let audio_request = |request_id: &str| TranscriptionRequest {
            request_id: request_id.to_string(),
            model: "whisper".to_string(),
            task: AudioTask::Transcribe,
            audio_base64: "AAAA".to_string(),
            filename: None,
            language: None,
            prompt: None,
            temperature: 0.0,
            word_timestamps: false,
        };

        let server_thread = std::thread::spawn(move || {
            let mut reader = BufReader::new(server.try_clone().unwrap());
            let mut writer = server;
            for _ in 0..2 {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                let GatewayCommand::Transcription { request } =
                    decode_gateway_command(&line).unwrap()
                else {
                    panic!("expected transcription command");
                };
                let event = if request.request_id == "audio-ok" {
                    WorkerEvent::Transcription {
                        response: TranscriptionResponse {
                            request_id: request.request_id,
                            model: request.model,
                            task: request.task,
                            text: "hello".to_string(),
                            language: "english".to_string(),
                            language_code: "en".to_string(),
                            duration: 2.5,
                            segments: vec![],
                            words: vec![],
                            audio_decode_latency_ms: Some(4),
                            inference_latency_ms: Some(30),
                        },
                    }
                } else {
                    WorkerEvent::Error {
                        code: "INVALID_REQUEST".to_string(),
                        request_id: request.request_id,
                        message: "unable to decode audio".to_string(),
                    }
                };
                writeln!(writer, "{}", encode_worker_event(&event).unwrap()).unwrap();
                writer.flush().unwrap();
            }
        });

        let response = worker.transcribe(audio_request("audio-ok")).unwrap();
        assert_eq!(response.text, "hello");
        let error = worker.transcribe(audio_request("audio-bad")).unwrap_err();
        assert!(
            matches!(error, GatewayError::InvalidRequest(message) if message.contains("decode"))
        );
        server_thread.join().unwrap();

        let rendered = metrics.render_prometheus(0);
        assert!(rendered.contains(
            "mlx_audio_input_ms_by_backend_total{backend=\"mlx-audio\",task=\"transcribe\"} 2500"
        ));
        assert!(rendered.contains("kind=\"audio_inference\""));
    }

    #[test]
    fn synthesis_routes_result_worker_failure_and_disconnect() {
        use mlx_runtime_protocol::{SpeechFormat, SpeechRequest, SpeechResponse};

        let (client, server) = UnixStream::pair().unwrap();
        let metrics = Arc::new(MetricsRegistry::new());
        let worker = WorkerClient::new(client, metrics.clone()).unwrap();
        let speech_request = |request_id: &str| SpeechRequest {
            request_id: request_id.to_string(),
            model: "tts".to_string(),
            input: "hello".to_string(),
            voice: "F1".to_string(),
            language: Some("en".to_string()),
            response_format: SpeechFormat::Opus,
        };

        let server_thread = std::thread::spawn(move || {
            let mut reader = BufReader::new(server.try_clone().unwrap());
            let mut writer = server;
            for _ in 0..3 {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                let GatewayCommand::Speech { request } = decode_gateway_command(&line).unwrap()
                else {
                    panic!("expected speech command");
                };
                let event = match request.request_id.as_str() {
                    "speech-ok" => WorkerEvent::Speech {
                        response: SpeechResponse {
                            request_id: request.request_id,
                            model: request.model,
                            audio_base64: "T2dnUw==".to_string(),
                            duration: 1.25,
                            inference_latency_ms: Some(80),
                            audio_encode_latency_ms: Some(9),
                        },
                    },
                    "speech-crash" => WorkerEvent::Error {
                        code: "WORKER_ERROR".to_string(),
                        request_id: request.request_id,
                        message: "speech synthesis failed".to_string(),
                    },
                    _ => return,
                };
                writeln!(writer, "{}", encode_worker_event(&event).unwrap()).unwrap();
                writer.flush().unwrap();
            }
        });

        let response = worker.synthesize(speech_request("speech-ok")).unwrap();
        assert_eq!(response.audio_base64, "T2dnUw==");
        let crash = worker.synthesize(speech_request("speech-crash"));
        assert!(matches!(crash, Err(GatewayError::Protocol(_))));
        let disconnected = worker.synthesize(speech_request("speech-lost"));
        assert!(matches!(disconnected, Err(GatewayError::Protocol(_))));
        server_thread.join().unwrap();

        let rendered = metrics.render_prometheus(0);
        assert!(
            rendered.contains("mlx_audio_output_ms_by_backend_total{backend=\"mlx-speech\"} 1250")
        );
        assert!(rendered.contains("kind=\"speech_encode\""));
    }

    #[test]
    fn disconnect_fails_all_inflight_requests() {
        let (client, server) = UnixStream::pair().unwrap();
        let metrics = Arc::new(MetricsRegistry::new());
        let worker = Arc::new(WorkerClient::new(client, metrics).unwrap());

        let server_thread = std::thread::spawn(move || {
            let mut reader = BufReader::new(server);
            let mut line = String::new();
            let bytes = reader.read_line(&mut line).unwrap();
            assert!(bytes > 0);
        });

        let result = worker.complete_chat(request("req-1"));
        server_thread.join().unwrap();

        assert!(
            matches!(result, Err(GatewayError::Protocol(message)) if message.contains("closed the inference socket"))
        );
    }

    #[test]
    fn scheduler_metrics_events_update_gauges_without_blocking_response_routing() {
        let (client, server) = UnixStream::pair().unwrap();
        let metrics = Arc::new(MetricsRegistry::new());
        let worker = WorkerClient::new(client, Arc::clone(&metrics)).unwrap();

        let server_thread = std::thread::spawn(move || {
            let mut reader = BufReader::new(server.try_clone().unwrap());
            let mut writer = server;
            let mut line = String::new();
            let bytes = reader.read_line(&mut line).unwrap();
            assert!(bytes > 0);

            let metrics_event = WorkerEvent::SchedulerMetrics {
                metrics: mlx_runtime_protocol::SchedulerMetricsEvent {
                    backend: "native-mlx".to_string(),
                    modality: "text".to_string(),
                    phase: "decode".to_string(),
                    scheduled_tokens: 2,
                    batch_size: 2,
                    waiting_requests: 1,
                    running_requests: 2,
                    scheduler_tick_latency_ms: 3,
                    scheduler_select_ms: Some(4),
                    scheduler_cache_probe_ms: Some(5),
                    scheduler_cache_acquire_ms: Some(6),
                    scheduler_cache_publish_ms: Some(7),
                    scheduler_apply_ms: Some(8),
                    scheduler_queue_wait_ms: Some(9),
                    cancellation_latency_ms: Some(10),
                    scheduling_policy: Some("lpm".to_string()),
                    execution_mode: Some("overlap".to_string()),
                    forward_mode: Some("mixed".to_string()),
                    physical_batch_size: Some(2),
                    model_forward_count: Some(1),
                    cache_backend: Some("paged-mlx".to_string()),
                    attention_backend: Some("native-metal-paged-sdpa".to_string()),
                    attention_mode: Some("mixed".to_string()),
                    attention_time_ms: Some(4),
                    executor_prepare_ms: Some(5),
                    executor_reserve_ms: Some(6),
                    executor_forward_ms: Some(7),
                    executor_sample_ms: Some(8),
                    executor_dispatch_ms: Some(1),
                    executor_eval_ms: Some(9),
                    executor_commit_ms: Some(10),
                    model_graph_embedding_ms: Some(11),
                    model_graph_projection_total_ms: Some(12),
                    model_graph_attention_ms: Some(13),
                    model_graph_mlp_total_ms: Some(14),
                    model_graph_norm_ms: Some(15),
                    model_graph_lm_head_ms: Some(16),
                    model_graph_layer_total_ms: Some(17),
                    model_graph_worst_layer_ms: Some(18),
                    model_graph_worst_layer_index: Some(1),
                    total_pages: Some(16),
                    used_pages: Some(2),
                    free_pages: Some(14),
                    pinned_pages: Some(1),
                    internal_fragmentation_tokens: Some(3),
                    active_kv_bytes: Some(1024),
                    allocation_failures: Some(0),
                    page_size: Some(16),
                    prefix_strategy: Some("block-hash".to_string()),
                    prefix_queries: Some(3),
                    prefix_hits: Some(1),
                    prefix_misses: Some(2),
                    prefix_reused_tokens: Some(4),
                    prefix_reused_pages: Some(1),
                    prefix_entries: Some(2),
                    prefix_bytes: Some(1024),
                    prefix_pinned_pages: Some(1),
                    prefix_collisions_rejected: Some(0),
                    prefix_evictions: Some(1),
                    radix_nodes: Some(5),
                    radix_splits: Some(2),
                    radix_shared_pages: Some(3),
                    radix_protected_pages: Some(1),
                    radix_evictable_pages: Some(2),
                    radix_tree_depth: Some(8),
                    radix_leaf_evictions: Some(1),
                },
            };
            let response_event = WorkerEvent::ChatCompletion {
                response: ChatCompletionResponse {
                    request_id: "req-1".to_string(),
                    model: "test-model".to_string(),
                    text: "ok".to_string(),
                    finish_reason: "stop".to_string(),
                    prompt_tokens: 4,
                    completion_tokens: 1,
                    ..Default::default()
                },
                image_count: None,
                image_preprocess_latency_ms: None,
                prompt_template_latency_ms: None,
                prompt_cache_hit: None,
                cached_tokens: None,
                prompt_cache_bytes: None,
                active_batch_cache_bytes: None,
                prompt_batch_size: None,
                decode_batch_size: None,
                configured_prompt_batch_size: None,
                configured_decode_batch_size: None,
                backend: Some("v1".to_string()),
                modality: Some("text".to_string()),
                apc_mode: None,
                scheduler_stage: None,
                cancellation_stage: None,
                queue_time_ms: None,
                gateway_queue_wait_ms: None,
                scheduler_queue_wait_ms: None,
                prefill_time_ms: None,
                ttft_ms: None,
                decode_time_ms: None,
                completion_time_ms: None,
                scheduler_tick_latency_ms: None,
                cancellation_latency_ms: None,
                arbitration_delay_ms: None,
                worker_cancellation_count: None,
                worker_error_count: None,
                vision_feature_cache_hit: None,
                vision_feature_cache_bytes: None,
                vision_feature_cache_entries: None,
                vision_feature_cache_evictions: None,
                vision_encoder_latency_ms: None,
                embedding_latency_ms: None,
                prompt_cache_entries: None,
                prompt_cache_evictions: None,
                peak_memory_bytes: None,
                image_width: None,
                image_height: None,
            };

            for event in [metrics_event, response_event] {
                let encoded = encode_worker_event(&event).unwrap();
                writeln!(writer, "{encoded}").unwrap();
                writer.flush().unwrap();
            }
        });

        let response = worker.complete_chat(request("req-1")).unwrap();
        server_thread.join().unwrap();

        assert_eq!(response.text, "ok");
        let rendered = metrics.render_prometheus(0);
        assert!(rendered.contains("mlx_scheduler_requests_by_backend{backend=\"native-mlx\",modality=\"text\",state=\"running\"} 2"));
        assert!(rendered.contains("mlx_scheduled_tokens_by_backend{backend=\"native-mlx\",modality=\"text\",phase=\"decode\"} 2"));
        assert!(rendered.contains("mlx_scheduler_stage_latency_by_backend_ms{backend=\"native-mlx\",modality=\"text\",phase=\"decode\",forward_mode=\"mixed\",kind=\"cache_publish\"} 7"));
        assert!(rendered.contains("mlx_executor_physical_batch_size_by_backend{backend=\"native-mlx\",modality=\"text\",forward_mode=\"mixed\"} 2"));
        assert!(rendered.contains("mlx_executor_model_forward_count_by_backend{backend=\"native-mlx\",modality=\"text\",forward_mode=\"mixed\"} 1"));
        assert!(rendered.contains("mlx_kv_cache_pages_by_backend{backend=\"paged-mlx\",modality=\"text\",state=\"used\"} 2"));
        assert!(rendered.contains("mlx_kv_cache_fragmentation_tokens_by_backend{backend=\"paged-mlx\",modality=\"text\"} 3"));
        assert!(rendered.contains(
            "mlx_kv_cache_active_bytes_by_backend{backend=\"paged-mlx\",modality=\"text\"} 1024"
        ));
        assert!(rendered.contains(
            "mlx_kv_cache_page_size_by_backend{backend=\"paged-mlx\",modality=\"text\"} 16"
        ));
        assert!(rendered.contains("mlx_attention_time_by_backend_ms{backend=\"native-metal-paged-sdpa\",mode=\"mixed\",modality=\"text\"} 4"));
        assert!(rendered.contains("mlx_executor_stage_latency_by_backend_ms{backend=\"native-mlx\",modality=\"text\",forward_mode=\"mixed\",kind=\"eval\"} 9"));
        assert!(rendered.contains("mlx_executor_stage_latency_by_backend_ms{backend=\"native-mlx\",modality=\"text\",forward_mode=\"mixed\",kind=\"commit\"} 10"));
        assert!(rendered.contains("mlx_model_graph_latency_by_backend_ms{backend=\"native-mlx\",modality=\"text\",forward_mode=\"mixed\",kind=\"attention\"} 13"));
        assert!(rendered.contains("mlx_model_graph_latency_by_backend_ms{backend=\"native-mlx\",modality=\"text\",forward_mode=\"mixed\",kind=\"mlp\"} 14"));
        assert!(rendered.contains("mlx_model_graph_worst_layer_by_backend_ms{backend=\"native-mlx\",modality=\"text\",forward_mode=\"mixed\"} 18"));
        assert!(rendered.contains("mlx_model_graph_worst_layer_index_by_backend{backend=\"native-mlx\",modality=\"text\",forward_mode=\"mixed\"} 1"));
        assert!(rendered.contains("mlx_prefix_cache_hits_by_backend{backend=\"native-mlx\",modality=\"text\",strategy=\"block-hash\"} 1"));
        assert!(rendered.contains("mlx_prefix_cache_reused_tokens_by_backend{backend=\"native-mlx\",modality=\"text\",strategy=\"block-hash\"} 4"));
        assert!(rendered.contains("mlx_prefix_cache_collisions_rejected_by_backend{backend=\"native-mlx\",modality=\"text\",strategy=\"block-hash\"} 0"));
        assert!(rendered.contains("mlx_radix_cache_by_backend{backend=\"native-mlx\",modality=\"text\",strategy=\"block-hash\",kind=\"nodes\"} 5"));
        assert!(rendered.contains("mlx_radix_cache_by_backend{backend=\"native-mlx\",modality=\"text\",strategy=\"block-hash\",kind=\"splits\"} 2"));
        assert!(rendered.contains("mlx_radix_cache_by_backend{backend=\"native-mlx\",modality=\"text\",strategy=\"block-hash\",kind=\"tree_depth\"} 8"));
    }

    fn answer_with(server: UnixStream, lines: &[&str]) -> std::thread::JoinHandle<()> {
        let lines = lines.join("\n");
        std::thread::spawn(move || {
            let mut reader = BufReader::new(server.try_clone().unwrap());
            let mut writer = server;
            let mut command = String::new();
            assert!(reader.read_line(&mut command).unwrap() > 0);
            writeln!(writer, "{lines}").unwrap();
            writer.flush().unwrap();
            let mut rest = String::new();
            let _ = reader.read_line(&mut rest);
        })
    }

    #[test]
    fn streamed_tool_calls_are_delivered_and_counted() {
        let (client, server) = UnixStream::pair().unwrap();
        let metrics = Arc::new(MetricsRegistry::new());
        let worker = WorkerClient::new(client, Arc::clone(&metrics)).unwrap();
        let server_thread = answer_with(
            server,
            &[
                r#"{"type":"chat_completion_delta","delta":{"request_id":"req-1","delta":"","reasoning":"why"}}"#,
                r#"{"type":"chat_completion_delta","delta":{"request_id":"req-1","delta":"","tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"weather","arguments":"{}"}}]}}"#,
                r#"{"type":"chat_completion","response":{"request_id":"req-1","model":"test-model","text":"","finish_reason":"tool_calls","prompt_tokens":4,"completion_tokens":2,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"weather","arguments":"{}"}}],"tool_parser":"json_tools","tool_parse_failures":3},"backend":"native-mlx","modality":"text"}"#,
            ],
        );

        let mut deltas = Vec::new();
        let response = worker
            .stream_chat(request("req-1"), &mut |delta| {
                deltas.push(delta);
                Ok(())
            })
            .unwrap();
        drop(worker);
        server_thread.join().unwrap();

        assert_eq!(deltas[0].reasoning.as_deref(), Some("why"));
        assert_eq!(deltas[1].tool_calls[0].call.function.name, "weather");
        assert_eq!(response.tool_calls.len(), 1);
        let rendered = metrics.render_prometheus(0);
        assert!(rendered.contains("mlx_tool_calls_total{"), "{rendered}");
        assert!(rendered.contains("mlx_tool_call_parse_failures_total{"));
        assert!(rendered.contains("parser=\"json_tools\""));
    }

    #[test]
    fn tools_not_supported_error_keeps_its_kind() {
        let (client, server) = UnixStream::pair().unwrap();
        let worker = WorkerClient::new(client, Arc::new(MetricsRegistry::new())).unwrap();
        let server_thread = answer_with(
            server,
            &[
                r#"{"type":"error","code":"TOOLS_NOT_SUPPORTED","request_id":"req-1","message":"model 'm'"}"#,
            ],
        );

        let result = worker.complete_chat(request("req-1"));
        drop(worker);
        server_thread.join().unwrap();

        assert!(
            matches!(result, Err(GatewayError::ToolsNotSupported(message)) if message == "model 'm'")
        );
    }
}
