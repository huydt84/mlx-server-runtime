use serde::{Deserialize, Deserializer, Serialize};

/// Health check marker reserved for future worker ping support.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HealthCheck;

/// Content of a chat message — plain text string or structured parts with images.
///
/// Text-only messages are serialized as `"string"` for backward compatibility.
/// VLM messages are serialized as `[{ "type": "text", "text": "..." }, ...]`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    /// Plain text content (standard OpenAI format).
    Text(String),
    /// Structured content parts (text + images for VLM).
    Parts(Vec<ContentPart>),
}

impl MessageContent {
    /// Returns true if the content is non-empty.
    pub fn has_content(&self) -> bool {
        match self {
            MessageContent::Text(s) => !s.trim().is_empty(),
            MessageContent::Parts(parts) => {
                !parts.is_empty()
                    && parts.iter().any(|p| match p {
                        ContentPart::Text { text } => !text.trim().is_empty(),
                        ContentPart::ImageUrl { .. } => true,
                    })
            }
        }
    }
}

impl Default for MessageContent {
    fn default() -> Self {
        MessageContent::Text(String::new())
    }
}

impl From<String> for MessageContent {
    fn from(s: String) -> Self {
        MessageContent::Text(s)
    }
}

impl From<&str> for MessageContent {
    fn from(s: &str) -> Self {
        MessageContent::Text(s.to_string())
    }
}

/// A single content part in a structured VLM message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    /// A text content block.
    Text {
        /// The text payload.
        text: String,
    },
    /// An image URL or data URI content block.
    ImageUrl {
        /// Image location metadata.
        image_url: ImageUrl,
    },
}

/// Image source for a VLM content part.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageUrl {
    /// URL, local path, or base64 data URI for the image.
    pub url: String,
    /// Optional detail hint ("auto", "low", "high").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// A chat message in OpenAI-compatible format.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    /// The message role.
    pub role: MessageRole,
    /// The message content (text or structured parts with images). A missing
    /// or null content is empty text.
    #[serde(default, deserialize_with = "null_as_default")]
    pub content: MessageContent,
    /// Tool calls the assistant made in this message.
    #[serde(
        default,
        deserialize_with = "null_as_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub tool_calls: Vec<ToolCall>,
    /// Id of the tool call a tool message answers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Name of the function a tool message answers for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Thinking text of an earlier assistant message.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

impl ChatMessage {
    /// Creates a message that holds only content.
    pub fn new(role: MessageRole, content: impl Into<MessageContent>) -> Self {
        Self {
            role,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            reasoning_content: None,
        }
    }
}

/// A function call made by the assistant, in OpenAI-compatible format.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    /// Call identifier that tool messages refer to.
    pub id: String,
    /// The kind of tool; only functions exist.
    #[serde(rename = "type")]
    pub kind: ToolKind,
    /// The called function.
    pub function: FunctionCall,
}

/// The supported tool kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolKind {
    /// A function tool.
    Function,
}

/// Name and arguments of a called function.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FunctionCall {
    /// Function name.
    pub name: String,
    /// JSON text of the arguments object.
    pub arguments: String,
}

fn null_as_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

/// The supported chat roles.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MessageRole {
    /// System message.
    System,
    /// User message.
    User,
    /// Assistant message.
    Assistant,
    /// Result of a tool call.
    Tool,
}

/// A single non-streaming chat completion request sent to the worker.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatCompletionRequest {
    /// Request identifier generated by the gateway.
    pub request_id: String,
    /// Model id requested by the client.
    pub model: String,
    /// Chat history.
    pub messages: Vec<ChatMessage>,
    /// Maximum number of generated tokens.
    pub max_tokens: u32,
    /// Sampling temperature.
    pub temperature: f32,
    /// Top-p sampling cutoff.
    pub top_p: f32,
    /// Maximum prompt tokens allowed for this request.
    pub max_prompt_tokens: u32,
    /// Maximum completion tokens allowed for this request.
    pub max_completion_tokens: u32,
    /// Maximum total tokens allowed for this request.
    pub max_total_tokens_per_request: u32,
    /// User-visible stop strings enforced by runtime.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stop: Vec<String>,
    /// Whether the request should stream token deltas.
    #[serde(default)]
    pub stream: bool,
    /// JSON text of the offered tool definitions. Text keeps the key order the
    /// client sent, which chat templates render into the prompt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<String>,
    /// Whether one reply may hold several tool calls; sent only with tools.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_message_serializes_without_tool_fields() {
        let message = ChatMessage::new(MessageRole::User, "hello");

        assert_eq!(
            serde_json::to_string(&message).unwrap(),
            r#"{"role":"user","content":"hello"}"#
        );
    }

    #[test]
    fn null_content_and_null_tool_calls_are_empty() {
        let message: ChatMessage = serde_json::from_str(
            r#"{"role":"assistant","content":null,"tool_calls":null,"refusal":null}"#,
        )
        .unwrap();

        assert_eq!(message, ChatMessage::new(MessageRole::Assistant, ""));
    }

    #[test]
    fn tool_history_round_trips() {
        let encoded = concat!(
            r#"{"role":"assistant","content":"","tool_calls":[{"id":"call_1","type":"function","#,
            r#""function":{"name":"weather","arguments":"{}"}}],"reasoning_content":"why"}"#
        );

        let message: ChatMessage = serde_json::from_str(encoded).unwrap();

        assert_eq!(message.tool_calls[0].function.name, "weather");
        assert_eq!(serde_json::to_string(&message).unwrap(), encoded);
    }

    #[test]
    fn tool_call_without_id_or_with_another_type_is_rejected() {
        for call in [
            r#"{"type":"function","function":{"name":"f","arguments":"{}"}}"#,
            r#"{"id":"call_1","type":"custom","function":{"name":"f","arguments":"{}"}}"#,
            r#"{"id":"call_1","type":"function","function":{"name":"f","arguments":{}}}"#,
        ] {
            assert!(serde_json::from_str::<ToolCall>(call).is_err(), "{call}");
        }
    }
}

/// Whisper task requested for an audio upload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioTask {
    /// Transcribe speech in its spoken language (`/v1/audio/transcriptions`).
    Transcribe,
    /// Translate speech into English text (`/v1/audio/translations`).
    Translate,
}

impl AudioTask {
    /// Returns the wire name of the task.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Transcribe => "transcribe",
            Self::Translate => "translate",
        }
    }
}

/// An audio transcription or translation request sent to the worker.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscriptionRequest {
    /// Request identifier generated by the gateway.
    pub request_id: String,
    /// Speech-to-text model id requested by the client.
    pub model: String,
    /// Whether to transcribe or translate to English.
    pub task: AudioTask,
    /// The uploaded audio file bytes, standard base64 encoded.
    pub audio_base64: String,
    /// Uploaded file name, used only as a format hint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filename: Option<String>,
    /// ISO-639-1 language of the input audio; detected when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// Text that conditions the first decoding window.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    /// Sampling temperature; `0` enables Whisper's temperature fallback.
    pub temperature: f32,
    /// Whether word-level timestamps are requested.
    #[serde(default)]
    pub word_timestamps: bool,
}

/// Audio encoding of a synthesized clip.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeechFormat {
    /// Mono Opus in an OGG container.
    Opus,
    /// Mono 16-bit PCM in a WAV container.
    Wav,
}

/// A text-to-speech request sent to the worker.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeechRequest {
    /// Request identifier generated by the gateway.
    pub request_id: String,
    /// Text-to-speech model id requested by the client.
    pub model: String,
    /// Plain text to speak.
    pub input: String,
    /// Voice name provided by the model.
    pub voice: String,
    /// ISO-639-1 language of the text, when the client names one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// Encoding of the returned clip.
    pub response_format: SpeechFormat,
}

impl std::fmt::Debug for SpeechRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpeechRequest")
            .field("request_id", &self.request_id)
            .field("model", &self.model)
            .field("input_characters", &self.input.chars().count())
            .field("voice", &self.voice)
            .field("language", &self.language)
            .field("response_format", &self.response_format)
            .finish()
    }
}

/// An image generation or editing request sent to the worker.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageRequest {
    /// Request identifier generated by the gateway.
    pub request_id: String,
    /// Image model id requested by the client.
    pub model: String,
    /// Text to draw, or the change to make to the reference images.
    pub prompt: String,
    /// Image width in pixels; the worker picks a size when it is absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    /// Image height in pixels; the worker picks a size when it is absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    /// Denoising steps; the model's own default when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps: Option<u32>,
    /// Noise seed; the worker draws one when it is absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u32>,
    /// Images to draw.
    pub count: u32,
    /// Encoded reference images to edit, each standard base64 encoded.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub references_base64: Vec<String>,
}

impl std::fmt::Debug for ImageRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImageRequest")
            .field("request_id", &self.request_id)
            .field("model", &self.model)
            .field("prompt_characters", &self.prompt.chars().count())
            .field("width", &self.width)
            .field("height", &self.height)
            .field("steps", &self.steps)
            .field("seed", &self.seed)
            .field("count", &self.count)
            .field("references", &self.references_base64.len())
            .finish()
    }
}

/// A text embedding request sent to the worker.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbeddingRequest {
    /// Request identifier generated by the gateway.
    pub request_id: String,
    /// Embedding model id requested by the client.
    pub model: String,
    /// Texts to embed, in response order.
    pub inputs: Vec<String>,
    /// Leading components to keep before normalization; all when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dimensions: Option<u32>,
}

impl std::fmt::Debug for EmbeddingRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EmbeddingRequest")
            .field("request_id", &self.request_id)
            .field("model", &self.model)
            .field("inputs", &self.inputs.len())
            .field("dimensions", &self.dimensions)
            .finish()
    }
}

/// A request to score documents against one query.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RerankRequest {
    /// Request identifier generated by the gateway.
    pub request_id: String,
    /// Reranker model id requested by the client.
    pub model: String,
    /// Query every document is scored against.
    pub query: String,
    /// Documents to score, in response order.
    pub documents: Vec<String>,
    /// Task description for the model; its default when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instruction: Option<String>,
}

impl std::fmt::Debug for RerankRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RerankRequest")
            .field("request_id", &self.request_id)
            .field("model", &self.model)
            .field("documents", &self.documents.len())
            .field("has_instruction", &self.instruction.is_some())
            .finish()
    }
}

/// How latent tokens are reduced before returning a world-model representation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorldPooling {
    /// Mean-pool over all patch tokens to return one vector.
    #[default]
    Mean,
    /// Return the full per-token latent grid without pooling.
    Tokens,
}

/// Request to encode image or video frames into world-model latent features.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldEncodeRequest {
    /// Request identifier generated by the gateway.
    pub request_id: String,
    /// World model id requested by the client.
    pub model: String,
    /// Input frames in temporal order, each standard base64 encoded.
    pub frames_base64: Vec<String>,
    /// Pooling applied to encoder tokens.
    #[serde(default)]
    pub pooling: WorldPooling,
    /// Whether to return concatenated multi-level hierarchical features when supported.
    #[serde(default)]
    pub hierarchical: bool,
    /// Whether to apply token-wise layer normalization to encoder outputs.
    #[serde(default)]
    pub normalize: bool,
}

impl std::fmt::Debug for WorldEncodeRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorldEncodeRequest")
            .field("request_id", &self.request_id)
            .field("model", &self.model)
            .field("frames", &self.frames_base64.len())
            .field("pooling", &self.pooling)
            .field("hierarchical", &self.hierarchical)
            .field("normalize", &self.normalize)
            .finish()
    }
}

/// Request to predict future or masked latent states with a world model.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct WorldPredictRequest {
    /// Request identifier generated by the gateway.
    pub request_id: String,
    /// World model id requested by the client.
    pub model: String,
    /// Context frames in temporal order, each standard base64 encoded.
    pub frames_base64: Vec<String>,
    /// Optional goal frames for energy computation, standard base64 encoded.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub goal_frames_base64: Vec<String>,
    /// Proprioceptive states for action-conditioned rollout (`[T, 7]`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub states: Vec<Vec<f32>>,
    /// Action vectors for action-conditioned rollout (`[horizon, 7]`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub actions: Vec<Vec<f32>>,
    /// Context patch indices for masked latent prediction.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub context_indices: Vec<u32>,
    /// Target patch indices for masked latent prediction.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub target_indices: Vec<u32>,
    /// Learnable mask token index for masked latent prediction.
    #[serde(default)]
    pub mask_index: u32,
    /// Pooling applied to predicted latent tokens.
    #[serde(default)]
    pub pooling: WorldPooling,
    /// Whether to apply token-wise layer normalization to latent representations.
    #[serde(default = "default_true")]
    pub normalize: bool,
}

fn default_true() -> bool {
    true
}

impl std::fmt::Debug for WorldPredictRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorldPredictRequest")
            .field("request_id", &self.request_id)
            .field("model", &self.model)
            .field("frames", &self.frames_base64.len())
            .field("goal_frames", &self.goal_frames_base64.len())
            .field("states", &self.states.len())
            .field("actions", &self.actions.len())
            .field("context_indices", &self.context_indices.len())
            .field("target_indices", &self.target_indices.len())
            .field("mask_index", &self.mask_index)
            .field("pooling", &self.pooling)
            .field("normalize", &self.normalize)
            .finish()
    }
}

/// Request to plan an action trajectory toward a goal observation using CEM.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct WorldPlanRequest {
    /// Request identifier generated by the gateway.
    pub request_id: String,
    /// World model id requested by the client.
    pub model: String,
    /// Current observation frames, each standard base64 encoded.
    pub frames_base64: Vec<String>,
    /// Target goal observation frames, each standard base64 encoded.
    pub goal_frames_base64: Vec<String>,
    /// Initial 7-DoF proprioceptive state `[x, y, z, rx, ry, rz, gripper]`.
    pub state: Vec<f32>,
    /// Number of rollout steps to plan.
    pub horizon: u32,
    /// Candidate action trajectories sampled per CEM iteration.
    pub samples: u32,
    /// Elite trajectories kept when updating the sampling distribution.
    pub topk: u32,
    /// Number of Cross-Entropy Method refinement iterations.
    pub cem_steps: u32,
    /// Per-axis translation clamp bound in meters.
    pub max_norm: f32,
    /// Optional RNG seed for reproducible planning.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u32>,
}

impl std::fmt::Debug for WorldPlanRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorldPlanRequest")
            .field("request_id", &self.request_id)
            .field("model", &self.model)
            .field("frames", &self.frames_base64.len())
            .field("goal_frames", &self.goal_frames_base64.len())
            .field("state_dim", &self.state.len())
            .field("horizon", &self.horizon)
            .field("samples", &self.samples)
            .field("topk", &self.topk)
            .field("cem_steps", &self.cem_steps)
            .field("max_norm", &self.max_norm)
            .field("seed", &self.seed)
            .finish()
    }
}
