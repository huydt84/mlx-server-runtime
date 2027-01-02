//! Shared bootstrap protocol types used by Rust and Python.

mod events;
mod request;
mod response;
mod status;

pub use events::{
    decode_gateway_command, decode_worker_event, decode_worker_message, encode_gateway_command,
    encode_worker_event, encode_worker_message, GatewayCommand, WorkerEvent, WorkerMessage,
};
pub use request::{
    AudioTask, ChatCompletionRequest, ChatMessage, ContentPart, EmbeddingRequest, FunctionCall,
    HealthCheck, ImageRequest, ImageUrl, MessageContent, MessageRole, RerankRequest, SpeechFormat,
    SpeechRequest, ToolCall, ToolKind, TranscriptionRequest, WorldEncodeRequest, WorldPlanRequest,
    WorldPooling, WorldPredictRequest,
};
pub use response::{
    BenchmarkResetState, ChatCompletionDelta, ChatCompletionResponse, EmbeddingResponse,
    ImageResponse, RerankResponse, SchedulerMetricsEvent, SpeechResponse, ToolCallDelta,
    TranscriptionResponse, TranscriptionSegment, TranscriptionWord, WorkerError, WorkerReady,
    WorldEncodeResponse, WorldPlanResponse, WorldPredictResponse,
};
pub use status::{ModelError, ModelKind, ModelLoadProgress, ModelState, ModelStatus, ModelSummary};
