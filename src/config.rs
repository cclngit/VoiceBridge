use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Placeholder returned instead of secrets by the HTTP API.
pub const REDACTED_SECRET: &str = "__voicebridge_redacted__";

static CONFIG_PATH: OnceLock<PathBuf> = OnceLock::new();
/// Serialises writes: the GUI thread and background tasks both save.
static SAVE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Register the configuration file used for every later save (honours `--config`).
pub fn set_config_path(path: PathBuf) {
    let _ = CONFIG_PATH.set(path);
}

pub fn config_path() -> PathBuf {
    CONFIG_PATH.get().cloned().unwrap_or_else(|| PathBuf::from("config.json"))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[derive(Default)]
#[serde(default)]
pub struct AppConfig {
    #[serde(default)]
    pub audio: AudioConfig,
    #[serde(default)]
    pub stt: SttConfig,
    #[serde(default)]
    pub translation: TranslationConfig,
    #[serde(default)]
    pub server: ServerConfig,
    #[serde(default)]
    pub obs: ObsConfig,
}


impl AppConfig {
    pub fn sanitize(&mut self) {
        use crate::stt::models::{ENGINE_HIBIKI, ENGINE_KYUTAI, ENGINE_REMOTE, ENGINE_WHISPER};
        // 0. Normalise engine identifiers (older versions used "remote_api").
        match self.stt.engine_type.as_str() {
            ENGINE_WHISPER | ENGINE_REMOTE | ENGINE_KYUTAI | ENGINE_HIBIKI => {}
            "remote_api" => self.stt.engine_type = ENGINE_REMOTE.to_string(),
            other => {
                tracing::warn!("Moteur STT inconnu '{}', retour à Whisper local.", other);
                self.stt.engine_type = ENGINE_WHISPER.to_string();
            }
        }
        match self.translation.engine.as_str() {
            crate::translate::engine::ENGINE_MADLAD
            | crate::translate::engine::ENGINE_LOCAL_LLM
            | crate::translate::engine::ENGINE_OFF => {}
            // "auto" used to send text to Google / MyMemory / LibreTranslate mirrors.
            _ => self.translation.engine = crate::translate::engine::ENGINE_MADLAD.to_string(),
        }
        if self.translation.madlad_model_dir.trim().is_empty() {
            self.translation.madlad_model_dir = default_madlad_dir();
        }
        // 100% local: endpoints must stay on this machine or the LAN.
        if !crate::netpolicy::is_local_endpoint(&self.stt.api_url) {
            tracing::warn!(
                "URL ASR '{}' refusée (adresse non locale) : remplacée par le serveur local.",
                self.stt.api_url
            );
            self.stt.api_url = default_api_url();
            self.stt.api_key = None;
            if self.stt.engine_type == ENGINE_REMOTE {
                self.stt.engine_type = ENGINE_WHISPER.to_string();
            }
        }
        if !crate::netpolicy::is_local_endpoint(&self.translation.local_api_url) {
            tracing::warn!(
                "URL LLM de traduction '{}' refusée (adresse non locale).",
                self.translation.local_api_url
            );
            self.translation.local_api_url = TranslationConfig::default().local_api_url;
            self.translation.api_key = None;
        }
        if self.stt.n_threads == 0 {
            self.stt.n_threads = crate::stt::recommended_cpu_threads();
        }

        // 1. If engine_type is remote_asr pointing to offline local server, fallback to whisper_local
        if self.stt.engine_type != "whisper_local" && self.stt.api_url.contains("127.0.0.1:8000")
            && (self.stt.model_id == "qwen3_asr" || self.stt.model_id.is_empty()) {
                self.stt.engine_type = "whisper_local".to_string();
                self.stt.model_id = "whisper_turbo_q5".to_string();
                self.stt.model_path = "models/ggml-large-v3-turbo-q5_0.bin".to_string();
                self.stt.model_url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin".to_string();
                self.stt.model_name = format!("Whisper Large-v3-Turbo Q5_0 ({})", crate::stt::active_whisper_backend_label());
            }

        self.obs.sanitize();
        // Drop extra sources that duplicate the main microphone or each other.
        let main = self.audio.device_name.clone().unwrap_or_default();
        let mut seen: Vec<(String, bool)> = vec![(main, false)];
        self.audio.extra_sources.retain(|s| {
            let key = (s.device_name.clone(), s.loopback);
            if s.device_name.trim().is_empty() || seen.contains(&key) {
                return false;
            }
            seen.push(key);
            true
        });

        // 2. Ensure languages are normalized
        if self.stt.language.trim().is_empty() {
            self.stt.language = "auto".to_string();
        }
        if self.translation.source_lang.trim().is_empty() {
            self.translation.source_lang = "auto".to_string();
        }
        if self.translation.target_lang.trim().is_empty() {
            self.translation.target_lang = "en".to_string();
        }
        clean_lang_code(&mut self.stt.language, "auto");
        clean_lang_code(&mut self.translation.source_lang, "auto");
        clean_lang_code(&mut self.translation.target_lang, "en");

        // 3. Prevent identity translation loop (e.g. source fr -> target fr)
        if !self.translation.source_lang.eq_ignore_ascii_case("auto")
            && self.translation.source_lang.eq_ignore_ascii_case(&self.translation.target_lang)
        {
            if self.translation.source_lang.eq_ignore_ascii_case("en") {
                self.translation.target_lang = "fr".to_string();
            } else {
                self.translation.target_lang = "en".to_string();
            }
        }

        // 4. If distil_whisper is selected with non-English language, switch to turbo
        if self.stt.model_id == "distil_whisper_large_v3"
            && !self.stt.language.eq_ignore_ascii_case("en")
            && !self.translation.source_lang.eq_ignore_ascii_case("en")
        {
            tracing::warn!("Distil-Whisper est réservé à l'anglais. Bascule automatique sur Whisper Large-v3-Turbo pour le support multilingue.");
            self.stt.model_id = "whisper_turbo_q5".to_string();
            self.stt.model_path = "models/ggml-large-v3-turbo-q5_0.bin".to_string();
            self.stt.model_url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin".to_string();
            self.stt.model_name = format!("Whisper Large-v3-Turbo Q5_0 ({})", crate::stt::active_whisper_backend_label());
        }
    }

    /// First launch: choose the GPU and the CPU thread count for this machine so the
    /// user never has to edit hardware settings by hand.
    pub fn auto_detect_hardware(&mut self) {
        self.stt.n_threads = crate::stt::recommended_cpu_threads();
        self.stt.gpu_backend = "auto".to_string();
        let devices = crate::stt::list_gpu_devices();
        match crate::stt::best_gpu_device(&devices) {
            Some(gpu) => {
                self.stt.use_gpu = true;
                self.stt.gpu_device = gpu.index;
                tracing::info!(
                    "Première configuration : GPU « {} » ({}, {} Mo), {} threads CPU.",
                    gpu.description, gpu.backend, gpu.vram_total_mb, self.stt.n_threads
                );
            }
            None => {
                // Keep GPU allowed: whisper.cpp falls back to CPU by itself, and a GPU
                // driver installed later is then picked up without touching settings.
                self.stt.use_gpu = true;
                self.stt.gpu_device = 0;
                tracing::info!(
                    "Première configuration : aucun GPU utilisable, Whisper sur CPU ({} threads).",
                    self.stt.n_threads
                );
            }
        }
    }

    pub fn load_or_default<P: AsRef<Path>>(path: P) -> Self {
        let path = path.as_ref();
        match fs::read_to_string(path) {
            Ok(content) => match serde_json::from_str::<Self>(&content) {
                Ok(mut cfg) => {
                    cfg.sanitize();
                    tracing::info!("Loaded configuration from {}", path.display());
                    return cfg;
                }
                Err(e) => {
                    // Keep the user's file aside instead of overwriting it.
                    let backup = backup_path(path);
                    let kept = fs::rename(path, &backup).is_ok();
                    tracing::warn!(
                        "Configuration {} illisible ({}). Réglages par défaut utilisés{}.",
                        path.display(),
                        e,
                        if kept { format!(", ancien fichier conservé dans {}", backup.display()) } else { String::new() }
                    );
                }
            },
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                // The file exists but cannot be read right now (permissions, antivirus):
                // run with defaults and leave the file untouched.
                tracing::warn!(
                    "Configuration {} inaccessible ({}). Réglages par défaut pour cette session.",
                    path.display(),
                    e
                );
                let mut cfg = Self::default();
                cfg.auto_detect_hardware();
                cfg.sanitize();
                return cfg;
            }
        }
        let mut default_cfg = Self::default();
        default_cfg.auto_detect_hardware();
        default_cfg.sanitize();
        let _ = default_cfg.save_to_file(path);
        default_cfg
    }

    /// Atomically write the configuration (temporary file + rename). Writes are
    /// serialised so two saves can never interleave.
    pub fn save_to_file<P: AsRef<Path>>(&self, path: P) -> Result<(), std::io::Error> {
        let path = path.as_ref();
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        let _guard = SAVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let tmp = path.with_extension(format!("json.{}.tmp", std::process::id()));
        fs::write(&tmp, json)?;
        fs::rename(&tmp, path).inspect_err(|_| {
            let _ = fs::remove_file(&tmp);
        })
    }

    /// Save to the configuration file selected at startup.
    pub fn save_default(&self) -> Result<(), std::io::Error> {
        let path = config_path();
        let res = self.save_to_file(&path);
        if let Err(e) = &res {
            tracing::error!("Impossible d'enregistrer la configuration {} : {}", path.display(), e);
        }
        res
    }

    /// Copy of the configuration safe to expose over HTTP (secrets masked).
    pub fn redacted(&self) -> Self {
        let mut c = self.clone();
        let mask = |k: &mut Option<String>| {
            if k.as_deref().is_some_and(|v| !v.is_empty()) {
                *k = Some(REDACTED_SECRET.to_string());
            }
        };
        mask(&mut c.stt.api_key);
        mask(&mut c.translation.api_key);
        c
    }

    /// Restore secrets that a client sent back masked.
    pub fn restore_redacted_secrets(&mut self, previous: &AppConfig) {
        if self.stt.api_key.as_deref() == Some(REDACTED_SECRET) {
            self.stt.api_key = previous.stt.api_key.clone();
        }
        if self.translation.api_key.as_deref() == Some(REDACTED_SECRET) {
            self.translation.api_key = previous.translation.api_key.clone();
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct AudioConfig {
    /// Main microphone (None = system default input).
    pub device_name: Option<String>,
    pub sample_rate: u32,
    pub vad_threshold: f32,
    pub vad_silence_duration_ms: u64,
    pub vad_min_speech_ms: u64,
    pub vad_max_speech_ms: u64,
    /// Name shown in subtitles for the main microphone ("" = none).
    pub speaker_label: String,
    /// Additional sources: other microphones, virtual cables, or what the PC plays.
    pub extra_sources: Vec<AudioSourceConfig>,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            device_name: None,
            sample_rate: 16000,
            vad_threshold: 0.015,
            vad_silence_duration_ms: 700,
            vad_min_speech_ms: 350,
            vad_max_speech_ms: 15000,
            speaker_label: String::new(),
            extra_sources: Vec::new(),
        }
    }
}

/// Id of the main microphone in the capture hub and the pipeline.
pub const MAIN_SOURCE_ID: &str = "main";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AudioSourceConfig {
    /// Stable identifier ("src-<millis>").
    pub id: String,
    pub device_name: String,
    /// Record what an output device plays (Windows "loopback"), e.g. a Discord call.
    #[serde(default)]
    pub loopback: bool,
    /// Speaker name shown in subtitles.
    #[serde(default)]
    pub label: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl AudioConfig {
    /// Sources the capture hub must open: the main microphone first, then the
    /// enabled extra sources.
    pub fn capture_specs(&self) -> Vec<crate::audio::SourceSpec> {
        let mut specs = vec![crate::audio::SourceSpec {
            id: MAIN_SOURCE_ID.to_string(),
            device_name: self.device_name.clone().filter(|d| !d.trim().is_empty()),
            loopback: false,
        }];
        for src in self.extra_sources.iter().filter(|s| s.enabled && !s.device_name.trim().is_empty()) {
            specs.push(crate::audio::SourceSpec {
                id: src.id.clone(),
                device_name: Some(src.device_name.clone()),
                loopback: src.loopback,
            });
        }
        specs
    }

    /// Speaker name for a source. With several sources, unnamed ones get a default
    /// name so viewers can still tell the voices apart.
    pub fn speaker_label(&self, source_id: &str) -> Option<String> {
        let several = self.extra_sources.iter().any(|s| s.enabled);
        if source_id == MAIN_SOURCE_ID {
            let label = self.speaker_label.trim();
            return if !label.is_empty() {
                Some(label.to_string())
            } else if several {
                Some("Interlocuteur 1".to_string())
            } else {
                None
            };
        }
        let idx = self.extra_sources.iter().position(|s| s.id == source_id)?;
        let label = self.extra_sources[idx].label.trim();
        Some(if label.is_empty() { format!("Interlocuteur {}", idx + 2) } else { label.to_string() })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SttConfig {
    #[serde(default = "default_engine_type")]
    pub engine_type: String, // "whisper_local", "remote_asr", "kyutai_streaming", "hibiki_streaming"
    #[serde(default = "default_model_id")]
    pub model_id: String, // catalog id (see stt::models)
    /// Whisper model file, or model directory for Kyutai / Hibiki.
    pub model_path: String,
    pub model_url: String,
    #[serde(default = "default_model_name")]
    pub model_name: String,
    #[serde(default = "default_api_url")]
    pub api_url: String,
    #[serde(default)]
    pub api_key: Option<String>,
    pub language: String,
    pub n_threads: usize,
    pub use_gpu: bool,
    #[serde(default = "default_gpu_backend")]
    pub gpu_backend: String, // "auto", "cuda", "vulkan", "metal", "rocm", "cpu"
    #[serde(default)]
    pub gpu_device: i32,
    #[serde(default)]
    pub flash_attn: bool,
    #[serde(default = "default_true")]
    pub enable_diarization: bool,
}

fn default_engine_type() -> String {
    "whisper_local".to_string()
}
fn default_model_id() -> String {
    "whisper_turbo_q5".to_string()
}
fn default_model_name() -> String {
    format!("Whisper Large-v3-Turbo Q5_0 ({})", crate::stt::active_whisper_backend_label())
}
fn default_api_url() -> String {
    "http://127.0.0.1:8000/v1/audio/transcriptions".to_string()
}
fn default_gpu_backend() -> String {
    "auto".to_string()
}
fn default_true() -> bool {
    true
}

impl Default for SttConfig {
    fn default() -> Self {
        Self {
            engine_type: default_engine_type(),
            model_id: default_model_id(),
            model_path: "models/ggml-large-v3-turbo-q5_0.bin".to_string(),
            model_url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin".to_string(),
            model_name: default_model_name(),
            api_url: default_api_url(),
            api_key: None,
            language: "auto".to_string(),
            n_threads: 4,
            use_gpu: true,
            gpu_backend: default_gpu_backend(),
            gpu_device: 0,
            flash_attn: false,
            enable_diarization: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TranslationConfig {
    pub enabled: bool,
    pub source_lang: String,
    pub target_lang: String,
    /// "madlad" (in-process MADLAD-400), "local_llm" (local OpenAI-compatible server) or "off".
    pub engine: String,
    pub local_api_url: String,
    pub model_name: String,
    pub api_key: Option<String>,
    /// Directory holding the MADLAD-400 model files.
    #[serde(default = "default_madlad_dir")]
    pub madlad_model_dir: String,
}

fn default_madlad_dir() -> String {
    crate::stt::models::MADLAD_DEFAULT_DIR.to_string()
}

impl Default for TranslationConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            source_lang: "auto".to_string(),
            target_lang: "en".to_string(),
            engine: crate::translate::engine::ENGINE_MADLAD.to_string(),
            local_api_url: "http://127.0.0.1:1234/v1/chat/completions".to_string(),
            model_name: "local-model".to_string(),
            api_key: None,
            madlad_model_dir: default_madlad_dir(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 3000,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ObsConfig {
    pub mode: String,            // "dual", "translated", "source"
    pub font_size: u32,          // px in a 1920 x 1080 scene
    pub text_color: String,      // colour of the main line, e.g. "#ffffff"
    pub highlight_color: String, // accent (speaker name, live dot)
    pub bg_color: String,        // legacy, kept for older configs
    pub fade_timeout_secs: u32,  // 0 = never fade
    pub position: String,        // "bottom", "top", "center"
    pub show_speaker: bool,
    pub theme: String,           // "band", "outline", "paper"
}

impl Default for ObsConfig {
    fn default() -> Self {
        Self {
            mode: "dual".to_string(),
            font_size: 36,
            text_color: "#ffffff".to_string(),
            highlight_color: "#2647d9".to_string(),
            bg_color: "rgba(0, 0, 0, 0.65)".to_string(),
            fade_timeout_secs: 6,
            position: "bottom".to_string(),
            show_speaker: true,
            theme: "band".to_string(),
        }
    }
}

impl ObsConfig {
    /// Keep values within what the overlay understands.
    pub fn sanitize(&mut self) {
        if !matches!(self.mode.as_str(), "dual" | "translated" | "source") {
            self.mode = "dual".into();
        }
        if !matches!(self.position.as_str(), "bottom" | "top" | "center") {
            self.position = "bottom".into();
        }
        self.theme = match self.theme.as_str() {
            "band" | "outline" | "paper" => self.theme.clone(),
            "netflix" => "outline".into(),
            _ => "band".into(),
        };
        self.font_size = self.font_size.clamp(16, 96);
        self.fade_timeout_secs = self.fade_timeout_secs.min(120);
        let is_hex = |c: &str| c.len() == 7 && c.starts_with('#') && c[1..].chars().all(|ch| ch.is_ascii_hexdigit());
        if !is_hex(&self.text_color) {
            self.text_color = "#ffffff".into();
        }
        if !is_hex(&self.highlight_color) {
            self.highlight_color = "#2647d9".into();
        }
    }
}

/// "config.json" -> "config.json.bad-<unix seconds>".
fn backup_path(path: &Path) -> PathBuf {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or_default();
    let mut name = path.file_name().map(|n| n.to_os_string()).unwrap_or_default();
    name.push(format!(".bad-{secs}"));
    path.with_file_name(name)
}

/// Language codes are shown in the interfaces: keep them to letters, digits, '-'
/// and '_' (blocks markup injection through the web API).
fn clean_lang_code(code: &mut String, fallback: &str) {
    let ok = !code.is_empty()
        && code.len() <= 12
        && code.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
    if !ok {
        *code = fallback.to_string();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_online_translation_engine_is_migrated_to_local() {
        let mut cfg = AppConfig::default();
        cfg.translation.engine = "auto".into();
        cfg.stt.engine_type = "remote_api".into();
        cfg.sanitize();
        assert_eq!(cfg.translation.engine, "madlad");
        assert_eq!(cfg.stt.engine_type, "remote_asr");
    }

    #[test]
    fn internet_endpoints_are_rejected() {
        let mut cfg = AppConfig::default();
        cfg.stt.engine_type = "remote_asr".into();
        cfg.stt.api_url = "https://evil.example.com/v1/audio/transcriptions".into();
        cfg.stt.api_key = Some("k".into());
        cfg.translation.local_api_url = "https://api.openai.com/v1/chat/completions".into();
        cfg.sanitize();
        assert!(cfg.stt.api_url.starts_with("http://127.0.0.1"));
        assert_eq!(cfg.stt.api_key, None);
        assert_eq!(cfg.stt.engine_type, "whisper_local");
        assert!(cfg.translation.local_api_url.starts_with("http://127.0.0.1"));
    }

    #[test]
    fn secrets_are_redacted_and_restored() {
        let mut cfg = AppConfig::default();
        cfg.stt.api_key = Some("secret-stt".into());
        cfg.translation.api_key = Some("secret-llm".into());
        let public = cfg.redacted();
        let json = serde_json::to_string(&public).unwrap();
        assert!(!json.contains("secret-stt") && !json.contains("secret-llm"));
        let mut incoming = public.clone();
        incoming.restore_redacted_secrets(&cfg);
        assert_eq!(incoming.stt.api_key.as_deref(), Some("secret-stt"));
        assert_eq!(incoming.translation.api_key.as_deref(), Some("secret-llm"));
    }

    #[test]
    fn partial_config_keeps_defaults_for_missing_fields() {
        let cfg: AppConfig = serde_json::from_str(r#"{"stt":{"language":"fr"},"server":{"port":4000}}"#).unwrap();
        assert_eq!(cfg.stt.language, "fr");
        assert_eq!(cfg.server.port, 4000);
        assert_eq!(cfg.server.host, "127.0.0.1");
        assert_eq!(cfg.translation.target_lang, "en");
    }

    #[test]
    fn unreadable_config_is_kept_aside_not_overwritten() {
        let dir = std::env::temp_dir().join(format!("vb-cfg-bad-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.json");
        std::fs::write(&path, "{ not json").unwrap();
        let cfg = AppConfig::load_or_default(&path);
        assert_eq!(cfg.server.port, 3000);
        let backups: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".bad-"))
            .collect();
        assert_eq!(backups.len(), 1, "the broken file is kept");
        assert_eq!(std::fs::read_to_string(backups[0].path()).unwrap(), "{ not json");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn language_codes_cannot_carry_markup() {
        let mut cfg = AppConfig::default();
        cfg.translation.target_lang = "<img src=x onerror=alert(1)>".into();
        cfg.stt.language = "fr".into();
        cfg.sanitize();
        assert_eq!(cfg.translation.target_lang, "en");
        assert_eq!(cfg.stt.language, "fr");
    }

    #[test]
    fn concurrent_saves_never_corrupt_the_file() {
        let dir = std::env::temp_dir().join(format!("vb-cfg-race-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.json");
        let handles: Vec<_> = (0..8u16)
            .map(|i| {
                let path = path.clone();
                std::thread::spawn(move || {
                    let mut cfg = AppConfig::default();
                    cfg.server.port = 4000 + i;
                    for _ in 0..20 {
                        cfg.save_to_file(&path).unwrap();
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        let loaded: AppConfig = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert!((4000..4008).contains(&loaded.server.port));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn obs_style_is_kept_within_supported_values() {
        let mut obs = ObsConfig {
            mode: "everything".into(),
            font_size: 400,
            text_color: "red; background: url(x)".into(),
            highlight_color: "#E5432F".into(),
            position: "left".into(),
            theme: "netflix".into(),
            fade_timeout_secs: 9999,
            ..ObsConfig::default()
        };
        obs.sanitize();
        assert_eq!(obs.mode, "dual");
        assert_eq!(obs.font_size, 96);
        assert_eq!(obs.text_color, "#ffffff");
        assert_eq!(obs.highlight_color, "#E5432F");
        assert_eq!(obs.position, "bottom");
        assert_eq!(obs.theme, "outline");
        assert_eq!(obs.fade_timeout_secs, 120);
        let mut small = ObsConfig { font_size: 2, theme: "paper".into(), ..ObsConfig::default() };
        small.sanitize();
        assert_eq!(small.font_size, 16);
        assert_eq!(small.theme, "paper");
    }

    #[test]
    fn older_configs_without_sources_still_load() {
        let json = r##"{"audio":{"device_name":"Mic","sample_rate":16000,"vad_threshold":0.015,
            "vad_silence_duration_ms":700,"vad_min_speech_ms":350,"vad_max_speech_ms":15000},
            "obs":{"mode":"dual","font_size":32,"text_color":"#ffffff","highlight_color":"#38bdf8",
            "bg_color":"rgba(0,0,0,0.65)","fade_timeout_secs":6,"position":"bottom","show_speaker":true}}"##;
        let mut cfg: AppConfig = serde_json::from_str(json).unwrap();
        cfg.sanitize();
        assert!(cfg.audio.extra_sources.is_empty());
        assert_eq!(cfg.obs.theme, "band");
        assert_eq!(cfg.audio.capture_specs().len(), 1);
        assert_eq!(cfg.audio.speaker_label(MAIN_SOURCE_ID), None);
    }

    #[test]
    fn several_sources_get_speaker_names() {
        let mut cfg = AppConfig::default();
        cfg.audio.device_name = Some("Mic".into());
        let src = |id: &str, dev: &str, loopback: bool, label: &str| AudioSourceConfig {
            id: id.into(),
            device_name: dev.into(),
            loopback,
            label: label.into(),
            enabled: true,
        };
        cfg.audio.extra_sources = vec![
            src("a", "Casque", false, "Lea"),
            src("b", "Haut-parleurs", true, ""),
            src("dup", "Mic", false, ""),
        ];
        cfg.sanitize();
        assert_eq!(cfg.audio.extra_sources.len(), 2, "the duplicate of the main mic is dropped");
        assert_eq!(cfg.audio.speaker_label(MAIN_SOURCE_ID).as_deref(), Some("Interlocuteur 1"));
        assert_eq!(cfg.audio.speaker_label("a").as_deref(), Some("Lea"));
        assert_eq!(cfg.audio.speaker_label("b").as_deref(), Some("Interlocuteur 3"));
        let specs = cfg.audio.capture_specs();
        assert_eq!(specs.len(), 3);
        assert!(specs[2].loopback);
    }

    #[test]
    fn save_is_atomic_and_round_trips() {
        let dir = std::env::temp_dir().join(format!("vb-cfg-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.json");
        let mut cfg = AppConfig::default();
        cfg.server.port = 4242;
        cfg.save_to_file(&path).unwrap();
        let loaded = AppConfig::load_or_default(&path);
        assert_eq!(loaded.server.port, 4242);
        let leftovers = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).filter(|e| e.file_name().to_string_lossy().ends_with(".tmp")).count();
        assert_eq!(leftovers, 0);
        let _ = std::fs::remove_dir_all(dir);
    }
}
