//! Real-time audio pipeline.
//!
//! ```text
//! capture hub (one CPAL stream per source) ──mono, device rate──▶ router task
//!   router: one lane per source ──resample 16 kHz──┬─▶ VAD ─▶ segment worker (Whisper / local ASR server)
//!                                                  └─▶ streaming worker thread (Kyutai STT / Hibiki, main source only)
//! segment worker / streaming worker ──Utterance──▶ translation worker ─▶ history + SSE + GUI
//! ```
//!
//! * Utterances are processed strictly in order by single workers, so subtitles never
//!   arrive out of order.
//! * Each source has its own resampler and VAD, so several people can speak on
//!   separate microphones; segments carry the source's speaker name.
//! * Heavy inference (Whisper, Kyutai, Hibiki, MADLAD) never runs on the async runtime:
//!   it uses `spawn_blocking` or dedicated threads.

use crate::audio::{AudioChunk, StreamingResampler};
use crate::config::{AudioConfig, MAIN_SOURCE_ID};
use crate::server::{AppState, PipelineEvent};
use crate::stt::models::{is_live_engine, ENGINE_HIBIKI, ENGINE_KYUTAI, ENGINE_WHISPER};
use crate::vad::SpeechSegmenter;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot};

pub const PIPELINE_RATE: u32 = 16_000;

/// A finalised utterance waiting for translation and publication.
#[derive(Debug, Clone)]
pub struct Utterance {
    pub text: String,
    pub speaker: Option<String>,
    /// Detected or configured spoken language ("auto" when unknown).
    pub language: String,
    pub stt_ms: u128,
    pub model_name: String,
    /// Already translated text (Hibiki produces the translation directly).
    pub pre_translated: Option<String>,
}

/// A VAD segment and the speaker of the source it came from.
struct Segment {
    pcm: Vec<f32>,
    speaker: Option<String>,
}

/// Per-source resampling and voice detection.
struct Lane {
    rate: u32,
    resampler: StreamingResampler,
    segmenter: SpeechSegmenter,
}

impl Lane {
    fn new(rate: u32, cfg: &AudioConfig) -> Self {
        Self {
            rate,
            resampler: StreamingResampler::new(rate, PIPELINE_RATE),
            segmenter: SpeechSegmenter::new(
                PIPELINE_RATE,
                cfg.vad_threshold,
                cfg.vad_silence_duration_ms,
                cfg.vad_min_speech_ms,
                cfg.vad_max_speech_ms,
            ),
        }
    }
}

/// Start the pipeline tasks.
pub fn spawn(state: AppState, mut audio_rx: mpsc::UnboundedReceiver<AudioChunk>) {
    let (segment_tx, segment_rx) = mpsc::channel::<Segment>(32);
    let utterance_rx = state.take_utterance_receiver();

    tokio::spawn(segment_worker(state.clone(), segment_rx));
    if let Some(rx) = utterance_rx {
        tokio::spawn(translation_worker(state.clone(), rx));
    }

    tokio::spawn(async move {
        let (mut audio_cfg, mut engine) = {
            let cfg = state.config.read().await;
            (cfg.audio.clone(), cfg.stt.engine_type.clone())
        };
        let mut lanes: HashMap<std::sync::Arc<str>, Lane> = HashMap::new();
        let mut last_config_check = Instant::now();
        let mut dropped_frames = 0usize;
        let mut dropped_segments = 0usize;
        tracing::info!("Pipeline audio démarré (→ {} Hz, 100 % en mémoire).", PIPELINE_RATE);

        while let Some(chunk) = audio_rx.recv().await {
            if state.is_shutting_down.load(Ordering::Relaxed) {
                break;
            }
            if last_config_check.elapsed() > Duration::from_millis(300) {
                {
                    let cfg = state.config.read().await;
                    audio_cfg = cfg.audio.clone();
                    if engine != cfg.stt.engine_type {
                        // Do not carry half a sentence over to another engine.
                        lanes.clear();
                    }
                    engine = cfg.stt.engine_type.clone();
                }
                // Forget sources that were removed.
                lanes.retain(|id, _| {
                    &**id == MAIN_SOURCE_ID || audio_cfg.extra_sources.iter().any(|s| s.enabled && *s.id == **id)
                });
                for lane in lanes.values_mut() {
                    lane.segmenter.update_params(
                        audio_cfg.vad_threshold,
                        audio_cfg.vad_silence_duration_ms,
                        audio_cfg.vad_min_speech_ms,
                        audio_cfg.vad_max_speech_ms,
                    );
                }
                last_config_check = Instant::now();
            }
            if !state.is_recording.load(Ordering::Relaxed) {
                // Paused: forget buffered audio so it is not glued to the next sentence.
                lanes.clear();
                continue;
            }

            let lane = lanes
                .entry(chunk.source.clone())
                .or_insert_with(|| Lane::new(chunk.rate, &audio_cfg));
            if lane.rate != chunk.rate {
                // The device behind this source changed.
                *lane = Lane::new(chunk.rate, &audio_cfg);
            }
            let pcm16 = lane.resampler.process(&chunk.samples);
            if pcm16.is_empty() {
                continue;
            }

            if engine == ENGINE_KYUTAI || engine == ENGINE_HIBIKI {
                // Streaming models run one session: they listen to the main source only.
                if &*chunk.source != MAIN_SOURCE_ID {
                    continue;
                }
                // While a model is (re)loading there is no worker: audio is simply skipped.
                match state.send_to_streaming_worker(pcm16) {
                    crate::server::state::StreamSend::Lagging => {
                        dropped_frames += 1;
                        if dropped_frames % 50 == 1 {
                            tracing::warn!(
                                "Le moteur de streaming ne suit pas le temps réel (GPU trop lent ou modèle en cours de chargement) : audio ignoré."
                            );
                        }
                    }
                    crate::server::state::StreamSend::Dead => {
                        if let Ok(mut slot) = state.streaming_worker.lock() {
                            slot.take();
                        }
                        let st = state.clone();
                        tokio::spawn(async move { st.fallback_to_whisper("le moteur de streaming s'est arrêté").await });
                    }
                    _ => {}
                }
                continue;
            }

            if let Some(pcm) = lane.segmenter.process_chunk(&pcm16) {
                let speaker = audio_cfg.speaker_label(&chunk.source);
                // Never wait here: if recognition is slower than speech, drop the newest
                // sentence rather than letting subtitles drift minutes behind.
                match segment_tx.try_send(Segment { pcm, speaker }) {
                    Ok(()) => {}
                    Err(mpsc::error::TrySendError::Full(_)) => {
                        dropped_segments += 1;
                        if dropped_segments % 5 == 1 {
                            tracing::warn!(
                                "Reconnaissance plus lente que la parole : phrase ignorée (choisissez un modèle plus léger)."
                            );
                        }
                    }
                    Err(mpsc::error::TrySendError::Closed(_)) => break,
                }
            }
        }
        tracing::info!("Pipeline audio arrêté.");
    });
}

/// Sequential speech-to-text for VAD segments (Whisper local or local ASR server).
async fn segment_worker(state: AppState, mut rx: mpsc::Receiver<Segment>) {
    let remote = crate::stt::RemoteAsrClient::new();
    while let Some(Segment { pcm: segment, speaker }) = rx.recv().await {
        if state.is_shutting_down.load(Ordering::Relaxed) {
            break;
        }
        let cfg = state.config.read().await.clone();
        if is_live_engine(&cfg.stt.engine_type) {
            // Sentences queued before switching to a live model: the live model already
            // heard them, and Whisper is unloaded in this mode.
            continue;
        }
        let language = effective_source_lang(&cfg);

        let result = if cfg.stt.engine_type == ENGINE_WHISPER {
            transcribe_whisper(&state, segment, &language).await
        } else {
            match remote.transcribe(&segment, &cfg.stt).await {
                Ok(res) => Ok(res),
                Err(err) => {
                    if state.is_shutting_down.load(Ordering::Relaxed) {
                        break;
                    }
                    tracing::warn!(
                        "Serveur ASR local injoignable ({}), bascule sur Whisper local.",
                        err
                    );
                    transcribe_whisper(&state, segment, &language).await
                }
            }
        };

        match result {
            Ok(res) => {
                let trimmed = res.text.trim();
                if is_blank_transcript(trimmed) {
                    continue;
                }
                tracing::info!("🗣️  [STT {} ({} ms)] {}", res.model_name, res.duration_ms, trimmed);
                state.submit_utterance(Utterance {
                    text: trimmed.to_string(),
                    speaker: speaker.or(res.speaker),
                    language: res.language,
                    stt_ms: res.duration_ms,
                    model_name: res.model_name,
                    pre_translated: None,
                });
            }
            Err(err) => tracing::error!("Erreur de reconnaissance vocale : {}", err),
        }
    }
}

async fn transcribe_whisper(
    state: &AppState,
    segment: Vec<f32>,
    language: &str,
) -> Result<crate::stt::engine::TranscriptionResult, String> {
    let whisper = state.whisper_engine.clone();
    let language = language.to_string();
    tokio::task::spawn_blocking(move || {
        let mut engine = whisper.blocking_lock();
        // Released while a live model was active: load it back on first use.
        engine.ensure_loaded().map_err(|e| format!("Whisper indisponible : {e}"))?;
        engine
            .transcribe(&segment, Some(&language), false)
            .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| format!("tâche Whisper interrompue : {e}"))?
}

/// Lines Whisper invents on silence or noise (learnt from subtitled videos).
const HALLUCINATIONS: &[&str] = &[
    "sous-titres réalisés par la communauté d'amara.org",
    "sous-titrage st' 501",
    "sous-titrage société radio-canada",
    "merci d'avoir regardé",
    "merci d'avoir regardé cette vidéo",
    "merci de votre attention",
    "thank you for watching",
    "thanks for watching",
    "subtitles by the amara.org community",
    "please subscribe",
    "♪",
];

fn is_blank_transcript(text: &str) -> bool {
    if text.is_empty()
        || ["[blank_audio]", "[silence]", "(silence)", "[music]", "[musique]", "(musique)"]
            .iter()
            .any(|t| text.eq_ignore_ascii_case(t))
    {
        return true;
    }
    let normalized: String = text
        .to_lowercase()
        .replace('\u{2019}', "'")
        .trim_matches(|c: char| c.is_whitespace() || matches!(c, '.' | '!' | '?' | '…' | '-'))
        .to_string();
    normalized.contains("amara.org") || HALLUCINATIONS.iter().any(|h| normalized == *h)
}

/// "pt-BR" -> "pt".
pub fn lang_primary(code: &str) -> String {
    code.trim().to_ascii_lowercase().split(['-', '_']).next().unwrap_or_default().to_string()
}

/// Settings the streaming threads need for every word, refreshed twice a second
/// instead of locking the configuration on each word.
struct LiveSettings {
    source_lang: String,
    target_lang: String,
    speaker: Option<String>,
    read_at: Instant,
}

impl LiveSettings {
    fn read(state: &AppState) -> Self {
        let cfg = state.config.blocking_read();
        Self {
            source_lang: effective_source_lang(&cfg),
            target_lang: cfg.translation.target_lang.clone(),
            speaker: cfg.audio.speaker_label(MAIN_SOURCE_ID),
            read_at: Instant::now(),
        }
    }

    fn refresh(&mut self, state: &AppState) {
        if self.read_at.elapsed() > Duration::from_millis(500) {
            *self = Self::read(state);
        }
    }
}

pub fn effective_source_lang(cfg: &crate::config::AppConfig) -> String {
    let lang = if !cfg.stt.language.trim().is_empty() {
        cfg.stt.language.clone()
    } else {
        cfg.translation.source_lang.clone()
    };
    if lang.trim().is_empty() { "auto".to_string() } else { lang }
}

/// Sequential translation + publication of finalised utterances.
async fn translation_worker(state: AppState, mut rx: mpsc::UnboundedReceiver<Utterance>) {
    while let Some(utt) = rx.recv().await {
        if state.is_shutting_down.load(Ordering::Relaxed) {
            break;
        }
        let target_lang = state.config.read().await.translation.target_lang.clone();
        let mut original = utt.text.clone();
        let mut source_lang = utt.language.clone();
        let (translated, trans_ms) = match &utt.pre_translated {
            Some(t) if lang_primary(&target_lang) == "en" => (t.clone(), 0),
            Some(english) => {
                // Hibiki only speaks English: translate its output into the chosen language,
                // and show the English line as the original.
                let svc = state.translation_service.read().await;
                let res = svc.translate(english, "en", &target_lang).await;
                original = english.clone();
                source_lang = "en".to_string();
                (res.translated_text, res.duration_ms)
            }
            None => {
                let svc = state.translation_service.read().await;
                let res = svc.translate(&utt.text, &utt.language, &target_lang).await;
                tracing::info!(
                    "🌐 [MT {} {} ms → {}] {}",
                    res.engine_used,
                    res.duration_ms,
                    target_lang,
                    res.translated_text
                );
                (res.translated_text, res.duration_ms)
            }
        };
        let event = PipelineEvent::new(
            original,
            translated,
            utt.speaker,
            source_lang,
            target_lang,
            utt.stt_ms,
            trans_ms,
            utt.model_name,
        );
        state.add_event(event).await;
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Streaming workers (Kyutai STT / Hibiki) — one dedicated OS thread each.
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamingKind {
    KyutaiStt,
    Hibiki,
}

pub struct StreamingWorker {
    pub kind: StreamingKind,
    pub device_label: String,
    tx: std::sync::mpsc::SyncSender<Vec<f32>>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerSend {
    Sent,
    /// Buffer full: the model is slower than real time.
    Full,
    /// The worker thread has stopped (crash or model error).
    Dead,
}

impl StreamingWorker {
    /// Try to hand 16 kHz audio to the worker without blocking the router.
    pub fn try_send(&self, pcm16: Vec<f32>) -> WorkerSend {
        match self.tx.try_send(pcm16) {
            Ok(()) => WorkerSend::Sent,
            Err(std::sync::mpsc::TrySendError::Full(_)) => WorkerSend::Full,
            Err(std::sync::mpsc::TrySendError::Disconnected(_)) => WorkerSend::Dead,
        }
    }
}

impl Drop for StreamingWorker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(t) = self.thread.take() {
            // The worker polls the stop flag every 200 ms.
            let _ = t.join();
        }
    }
}

/// Load a streaming model on a dedicated thread and start consuming audio.
/// Resolves once the model is loaded (or failed to load).
pub async fn start_streaming_worker(
    state: AppState,
    kind: StreamingKind,
    model_dir: String,
    use_gpu: bool,
    gpu_device: i32,
) -> Result<StreamingWorker, String> {
    // ~2 s of audio buffered at most (chunks are ~10-20 ms).
    let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<f32>>(200);
    let stop = Arc::new(AtomicBool::new(false));
    let (ready_tx, ready_rx) = oneshot::channel::<Result<String, String>>();
    let stop_thread = stop.clone();
    let dir = model_dir;
    let thread = std::thread::Builder::new()
        .name(format!("voicebridge-{kind:?}").to_lowercase())
        .spawn(move || {
            let device = crate::ml::resolve_device(crate::ml::DeviceSlot::Streaming, use_gpu, gpu_device);
            let label = crate::ml::device_label(&device).to_string();
            match kind {
                StreamingKind::KyutaiStt => {
                    match crate::stt::kyutai_engine::KyutaiStt::load(std::path::Path::new(&dir), &device) {
                        Ok(model) => {
                            let _ = ready_tx.send(Ok(label.clone()));
                            run_kyutai(state, model, rx, stop_thread, label);
                        }
                        Err(e) => {
                            let _ = ready_tx.send(Err(e));
                        }
                    }
                }
                StreamingKind::Hibiki => {
                    match crate::translate::HibikiTranslator::load(std::path::Path::new(&dir), &device) {
                        Ok(model) => {
                            let _ = ready_tx.send(Ok(label.clone()));
                            run_hibiki(state, model, rx, stop_thread, label);
                        }
                        Err(e) => {
                            let _ = ready_tx.send(Err(e));
                        }
                    }
                }
            }
        })
        .map_err(|e| format!("impossible de démarrer le thread de streaming : {e}"))?;

    match ready_rx.await {
        Ok(Ok(device_label)) => Ok(StreamingWorker {
            kind,
            device_label,
            tx,
            stop,
            thread: Some(thread),
        }),
        Ok(Err(e)) => {
            let _ = thread.join();
            Err(e)
        }
        Err(_) => Err("le thread de chargement du modèle s'est arrêté".into()),
    }
}

/// Tracks the real-time factor (processing time / audio duration) of a worker.
struct RtfMeter {
    audio_s: f64,
    busy_s: f64,
    last_report: Instant,
}

impl RtfMeter {
    fn new() -> Self {
        Self { audio_s: 0.0, busy_s: 0.0, last_report: Instant::now() }
    }

    fn record(&mut self, audio_samples_16k: usize, busy: Duration, name: &str) {
        self.audio_s += audio_samples_16k as f64 / PIPELINE_RATE as f64;
        self.busy_s += busy.as_secs_f64();
        if self.last_report.elapsed() > Duration::from_secs(30) && self.audio_s > 5.0 {
            let rtf = self.busy_s / self.audio_s;
            if rtf > 0.9 {
                tracing::warn!("{name} : facteur temps réel {:.2} (> 1 = plus lent que la parole).", rtf);
            } else {
                tracing::debug!("{name} : facteur temps réel {:.2}", rtf);
            }
            self.audio_s = 0.0;
            self.busy_s = 0.0;
            self.last_report = Instant::now();
        }
    }
}

fn run_kyutai(
    state: AppState,
    mut model: crate::stt::kyutai_engine::KyutaiStt,
    rx: std::sync::mpsc::Receiver<Vec<f32>>,
    stop: Arc<AtomicBool>,
    device_label: String,
) {
    use crate::stt::kyutai_engine::KyutaiEvent;
    let model_name = format!("Kyutai STT 1B ({device_label})");
    let mut up = StreamingResampler::new(PIPELINE_RATE, crate::stt::kyutai_engine::SAMPLE_RATE);
    let mut words: Vec<String> = Vec::new();
    let mut last_audio = Instant::now();
    let mut rtf = RtfMeter::new();
    let delay_ms = (model.audio_delay_s() * 1000.0) as u128;
    let mut live = LiveSettings::read(&state);
    tracing::info!("Kyutai STT en écoute sur {}.", device_label);

    let finalize = |words: &mut Vec<String>, live: &LiveSettings| {
        if words.is_empty() {
            return;
        }
        let text = words.join(" ");
        words.clear();
        tracing::info!("🗣️  [{}] {}", model_name, text);
        state.submit_utterance(Utterance {
            text,
            speaker: live.speaker.clone(),
            language: live.source_lang.clone(),
            stt_ms: delay_ms,
            model_name: model_name.clone(),
            pre_translated: None,
        });
    };

    while !stop.load(Ordering::Relaxed) {
        let events = match rx.recv_timeout(Duration::from_millis(200)) {
            Ok(pcm16) => {
                last_audio = Instant::now();
                let t0 = Instant::now();
                let pcm24 = up.process(&pcm16);
                let res = model.push_pcm(&pcm24);
                rtf.record(pcm16.len(), t0.elapsed(), "Kyutai STT");
                res
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                // Microphone paused: flush the words still inside the model delay.
                if !words.is_empty() && last_audio.elapsed() > Duration::from_millis(800) {
                    up.reset();
                    model.flush()
                } else {
                    continue;
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
        };
        let events = match events {
            Ok(ev) => ev,
            Err(e) => {
                tracing::error!("Kyutai STT : {e}");
                let _ = model.reset();
                words.clear();
                continue;
            }
        };
        live.refresh(&state);
        for ev in events {
            match ev {
                KyutaiEvent::Word { text, .. } => {
                    let ends_sentence = text.ends_with(['.', '?', '!']);
                    words.push(text);
                    let partial = words.join(" ");
                    let _ = state.event_tx.send(PipelineEvent::new_streaming(
                        partial,
                        String::new(),
                        live.speaker.clone(),
                        live.source_lang.clone(),
                        live.target_lang.clone(),
                        delay_ms,
                        model_name.clone(),
                    ));
                    if (ends_sentence && words.len() >= 3) || words.len() >= 40 {
                        finalize(&mut words, &live);
                    }
                }
                KyutaiEvent::EndOfTurn => finalize(&mut words, &live),
            }
        }
    }
    finalize(&mut words, &live);
    tracing::info!("Kyutai STT arrêté.");
}

fn run_hibiki(
    state: AppState,
    mut model: crate::translate::HibikiTranslator,
    rx: std::sync::mpsc::Receiver<Vec<f32>>,
    stop: Arc<AtomicBool>,
    device_label: String,
) {
    let model_name = format!("Kyutai Hibiki ({device_label})");
    let mut up = StreamingResampler::new(PIPELINE_RATE, crate::translate::hibiki_engine::SAMPLE_RATE);
    let mut sentence = String::new();
    let mut silent_since: Option<Instant> = None;
    let mut last_audio = Instant::now();
    let mut flushed_after_pause = true;
    let mut rtf = RtfMeter::new();
    let mut live = LiveSettings::read(&state);
    tracing::info!("Hibiki (FR → EN) en écoute sur {}.", device_label);

    let publish_final = |sentence: &mut String, live: &LiveSettings| {
        let text = sentence.trim().to_string();
        sentence.clear();
        if text.is_empty() {
            return;
        }
        tracing::info!("🌐 [{}] {}", model_name, text);
        state.submit_utterance(Utterance {
            text: String::new(),
            speaker: live.speaker.clone(),
            language: "fr".to_string(),
            stt_ms: 0,
            model_name: model_name.clone(),
            pre_translated: Some(text),
        });
    };

    while !stop.load(Ordering::Relaxed) {
        let pieces = match rx.recv_timeout(Duration::from_millis(200)) {
            Ok(pcm16) => {
                last_audio = Instant::now();
                flushed_after_pause = false;
                let rms = crate::audio::calculate_rms(&pcm16);
                if rms < 0.01 {
                    silent_since.get_or_insert_with(Instant::now);
                } else {
                    silent_since = None;
                }
                let t0 = Instant::now();
                let pcm24 = up.process(&pcm16);
                let res = model.push_pcm(&pcm24);
                rtf.record(pcm16.len(), t0.elapsed(), "Hibiki");
                res
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                if !flushed_after_pause && last_audio.elapsed() > Duration::from_millis(800) {
                    // Microphone paused: let Hibiki finish translating what it heard.
                    flushed_after_pause = true;
                    up.reset();
                    let res = model.flush(3.0);
                    if let Ok(p) = &res {
                        for piece in p {
                            sentence.push_str(piece);
                        }
                    }
                    publish_final(&mut sentence, &live);
                    model.reset();
                    continue;
                } else {
                    continue;
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
        };
        let pieces = match pieces {
            Ok(p) => p,
            Err(e) => {
                tracing::error!("Hibiki : {e}");
                model.reset();
                sentence.clear();
                continue;
            }
        };
        let mut changed = false;
        for piece in pieces {
            sentence.push_str(&piece);
            changed = true;
            let trimmed = sentence.trim_end();
            if trimmed.ends_with(['.', '?', '!']) && trimmed.split_whitespace().count() >= 3 {
                publish_final(&mut sentence, &live);
                changed = false;
            }
        }
        live.refresh(&state);
        if changed && !sentence.trim().is_empty() {
            let partial = sentence.trim().to_string();
            // When the chosen language is not English, the English text is only the
            // original line: the translation follows at the end of the sentence.
            let (original, translated) = if lang_primary(&live.target_lang) == "en" {
                (String::new(), partial)
            } else {
                (partial, String::new())
            };
            let _ = state.event_tx.send(PipelineEvent::new_streaming(
                original,
                translated,
                live.speaker.clone(),
                "fr".to_string(),
                live.target_lang.clone(),
                0,
                model_name.clone(),
            ));
        }
        // Long silence: close the sentence and recycle long sessions.
        let silent_for = silent_since.map(|t| t.elapsed()).unwrap_or_default();
        if silent_for > Duration::from_secs(4) && !sentence.trim().is_empty() {
            publish_final(&mut sentence, &live);
        }
        if model.should_recycle(silent_for > Duration::from_secs(2)) {
            tracing::debug!("Hibiki : nouvelle session ({} pas).", model.session_steps());
            publish_final(&mut sentence, &live);
            model.reset();
            up.reset();
        }
    }
    publish_final(&mut sentence, &live);
    tracing::info!("Hibiki arrêté.");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_hallucinations_are_dropped() {
        assert!(is_blank_transcript(""));
        assert!(is_blank_transcript("[BLANK_AUDIO]"));
        assert!(is_blank_transcript("Sous-titres réalisés par la communauté d'Amara.org"));
        assert!(is_blank_transcript("Merci d\u{2019}avoir regardé !"));
        assert!(is_blank_transcript("Thank you for watching."));
        assert!(!is_blank_transcript("Merci d'avoir regardé le match hier soir avec nous."));
        assert!(!is_blank_transcript("Bonjour à tous"));
    }

    #[test]
    fn segments_are_dropped_not_queued_when_recognition_lags() {
        let (tx, _rx) = mpsc::channel::<Segment>(1);
        assert!(tx.try_send(Segment { pcm: vec![0.0], speaker: None }).is_ok());
        assert!(matches!(
            tx.try_send(Segment { pcm: vec![0.0], speaker: None }),
            Err(mpsc::error::TrySendError::Full(_))
        ));
    }

    #[test]
    fn dead_streaming_worker_is_detected() {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<f32>>(1);
        let worker = StreamingWorker {
            kind: StreamingKind::KyutaiStt,
            device_label: "test".into(),
            tx,
            stop: Arc::new(AtomicBool::new(false)),
            thread: None,
        };
        assert_eq!(worker.try_send(vec![0.0]), WorkerSend::Sent);
        assert_eq!(worker.try_send(vec![0.0]), WorkerSend::Full);
        drop(rx);
        assert_eq!(worker.try_send(vec![0.0]), WorkerSend::Dead);
    }

    #[test]
    fn language_codes_reduce_to_primary_tag() {
        assert_eq!(lang_primary("pt-BR"), "pt");
        assert_eq!(lang_primary(" EN "), "en");
        assert_eq!(lang_primary("zh_Hant"), "zh");
    }
}
