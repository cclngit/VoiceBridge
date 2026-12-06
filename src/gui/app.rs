use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;
use std::time::Duration;

use gpui_kit::assets::{AllAssets, IconName};
use gpui_kit::component::{
    h_flex, v_flex,
    notification::Notification,
    scroll::ScrollableElement as _,
    input::{Input, InputEvent, InputState},
    tooltip::Tooltip,
    ActiveTheme as _, Icon, Sizable as _, StyledExt as _, TitleBar, WindowExt as _,
};
use gpui_kit::{
    anchored, deferred, div, img, prelude::FluentBuilder as _, px, relative, size, AnyElement, App,
    AppContext as _, BoxShadow, ClickEvent, ClipboardItem, Context, Div, ElementId, Entity, FocusHandle,
    Focusable, InteractiveElement as _, IntoElement, MouseDownEvent, ParentElement as _, Render, Rgba,
    SharedString, Stateful, StatefulInteractiveElement as _, Styled as _, Subscription, Window, WindowBounds,
    WindowOptions,
};

use crate::audio::{AudioDeviceManager, SourceStatus};
use crate::config::{AudioConfig, AudioSourceConfig, ObsConfig, MAIN_SOURCE_ID};
use crate::translate::support;
use crate::server::{AppState, PipelineEvent};
use crate::stt::models::{
    ENGINE_HIBIKI, ENGINE_KYUTAI, ENGINE_REMOTE, ENGINE_WHISPER, KIND_TRANSLATION, KYUTAI_STT_MODEL_ID,
};
use crate::stt::{get_available_models, is_model_installed, list_gpu_devices, GpuDeviceInfo, ModelMetadata};
use crate::translate::engine::{ENGINE_LOCAL_LLM, ENGINE_MADLAD, ENGINE_OFF};

// ═══════════════════════════════════════════════════════════════
// THEME COLORS (Cyber Neon Dark - matching docs/DESIGN.md)
// ═══════════════════════════════════════════════════════════════
const fn rgba_hex(hex: u32) -> Rgba {
    let r = ((hex >> 16) & 0xff) as f32 / 255.0;
    let g = ((hex >> 8) & 0xff) as f32 / 255.0;
    let b = (hex & 0xff) as f32 / 255.0;
    Rgba { r, g, b, a: 1.0 }
}

// Essence palette: paper, ink, one blue, one red.
const PAPER: Rgba = rgba_hex(0xF4F1EA);
const INK: Rgba = rgba_hex(0x1A1A1A);
const GREY: Rgba = rgba_hex(0xC6C6C6);
const GREY_DARK: Rgba = rgba_hex(0x9A9A9A);
const BLUE: Rgba = rgba_hex(0x2647D9);
const BLUE_DARK: Rgba = rgba_hex(0x1C36A8);
const BLUE_TINT: Rgba = rgba_hex(0xE3E8FB);
const RED: Rgba = rgba_hex(0xE5432F);
const WHITE: Rgba = rgba_hex(0xFFFFFF);
const TRANSPARENT: Rgba = Rgba { r: 0.0, g: 0.0, b: 0.0, a: 0.0 };

const TEXT_MUTED: Rgba = rgba_hex(0x5E5E5E);
const TEXT_DIM: Rgba = rgba_hex(0x8A8A8A);

// Older names still used by the update chip.
const BG_CARD: Rgba = WHITE;
const BG_CARD_HOVER: Rgba = PAPER;
const BORDER_DARK: Rgba = INK;
const TEXT_MAIN: Rgba = INK;
const TEXT_BODY: Rgba = INK;
const ACCENT_CYAN: Rgba = BLUE;
const ACCENT_GREEN: Rgba = INK;
const ACCENT_RED: Rgba = RED;
const ACCENT_YELLOW: Rgba = BLUE;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GuiTab {
    #[default]
    Direct = 0,
    Modeles = 1,
    Langues = 2,
    AudioVad = 3,
    Incrustation = 4,
}

/// State of the "new version" check shown in the title bar.
enum UpdateUi {
    Checking,
    UpToDate,
    Available(crate::updater::UpdateInfo),
    Downloading(crate::updater::UpdateInfo),
    /// macOS / Linux: the package was opened with the system installer.
    Handed(crate::updater::UpdateInfo),
    /// Details are logged; clicking retries.
    Failed,
}

pub struct VoiceBridgeApp {
    focus_handle: FocusHandle,
    state: AppState,
    tokio_handle: tokio::runtime::Handle,
    active_tab: GuiTab,

    // Live display state (Direct tab)
    latest_source_text: String,
    latest_trans_text: String,
    latest_source_lang: String,
    latest_target_lang: String,
    configured_source_lang: String,
    configured_target_lang: String,
    latest_stt_ms: u128,
    latest_trans_ms: u128,
    latest_model_used: String,

    // Real-time audio / pipeline metrics
    current_volume: f32,
    is_recording: bool,
    history_entries: Vec<PipelineEvent>,

    // Catalog & Devices
    models_catalog: Vec<ModelMetadata>,
    available_devices: Vec<String>,

    // GPU / CPU Hardware Acceleration configuration
    gpu_devices: Vec<GpuDeviceInfo>,
    use_gpu: bool,
    gpu_backend: String,
    gpu_device: i32,
    flash_attn: bool,
    n_threads: usize,

    // Model configuration
    active_model_id: String,
    active_engine: String,
    api_url_input: String,
    #[allow(dead_code)]
    api_key_input: String,
    local_server_status: String,

    // Background ASR process handle
    local_asr_child: Arc<std::sync::Mutex<Option<std::process::Child>>>,

    // VAD customization parameters
    vad_threshold: f32,
    vad_silence_ms: u64,
    vad_min_speech_ms: u64,
    vad_max_speech_ms: u64,

    // Download status
    download_msg: String,
    download_pct: f32,
    is_downloading: bool,
    download_model_id: String,

    // Translation engine ("madlad", "local_llm", "off") and engine status message
    translation_engine: String,
    translation_llm_url: String,
    engine_message: String,

    // Application update (GitHub Releases)
    update_state: UpdateUi,
    update_progress: Arc<AtomicU8>,

    // UI-only state for the redesigned settings
    open_menu: Option<&'static str>,
    advanced_tab: Option<GuiTab>,
    whisper_choice: String,
    hibiki_choice: String,

    // Audio sources and OBS overlay, mirrored from the configuration
    audio_cfg: AudioConfig,
    obs_cfg: ObsConfig,
    source_status: HashMap<String, SourceStatus>,
    loopback_devices: Vec<String>,
    name_inputs: HashMap<String, Entity<InputState>>,
    _subscriptions: Vec<Subscription>,
}

impl VoiceBridgeApp {
    pub fn new(
        state: AppState,
        tokio_handle: tokio::runtime::Handle,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let initial_cfg = state.config.blocking_read().clone();

        let api_url_input = if initial_cfg.stt.api_url.is_empty() {
            "http://127.0.0.1:8000/v1/audio/transcriptions".to_string()
        } else {
            initial_cfg.stt.api_url.clone()
        };
        let api_key_input = initial_cfg.stt.api_key.clone().unwrap_or_default();
        let active_model_id = initial_cfg.stt.model_id.clone();
        let active_engine = initial_cfg.stt.engine_type.clone();

        let devices: Vec<String> = AudioDeviceManager::list_input_devices()
            .into_iter()
            .map(|d| d.name)
            .collect();

        let models_catalog = get_available_models();
        let gpu_devices = list_gpu_devices();

        let init_src = if !initial_cfg.stt.language.is_empty() {
            initial_cfg.stt.language.clone()
        } else {
            initial_cfg.translation.source_lang.clone()
        };
        let init_tgt = initial_cfg.translation.target_lang.clone();

        let whisper_choice = if WHISPER_CHOICES.iter().any(|(id, _, _)| *id == active_model_id) {
            active_model_id.clone()
        } else {
            "whisper_turbo_q5".to_string()
        };
        let hibiki_choice = if HIBIKI_CHOICES.iter().any(|(id, _, _)| *id == active_model_id) {
            active_model_id.clone()
        } else {
            crate::stt::models::HIBIKI_1B_MODEL_ID.to_string()
        };

        let mut app = Self {
            focus_handle: cx.focus_handle(),
            state,
            tokio_handle,
            active_tab: GuiTab::Direct,
            latest_source_text: "En attente de parole…".to_string(),
            latest_trans_text: String::new(),
            latest_source_lang: if init_src == "auto" { "AUTO".to_string() } else { init_src.to_uppercase() },
            latest_target_lang: init_tgt.to_uppercase(),
            configured_source_lang: init_src,
            configured_target_lang: init_tgt,
            latest_stt_ms: 0,
            latest_trans_ms: 0,
            latest_model_used: String::new(),
            current_volume: 0.0,
            is_recording: true,
            history_entries: Vec::new(),
            models_catalog,
            available_devices: devices,
            gpu_devices,
            use_gpu: initial_cfg.stt.use_gpu,
            gpu_backend: initial_cfg.stt.gpu_backend.clone(),
            gpu_device: initial_cfg.stt.gpu_device,
            flash_attn: initial_cfg.stt.flash_attn,
            n_threads: initial_cfg.stt.n_threads.max(1),
            active_model_id,
            active_engine,
            api_url_input,
            api_key_input,
            local_server_status: "Arrêté".to_string(),
            local_asr_child: Arc::new(std::sync::Mutex::new(None)),
            vad_threshold: initial_cfg.audio.vad_threshold,
            vad_silence_ms: initial_cfg.audio.vad_silence_duration_ms,
            vad_min_speech_ms: initial_cfg.audio.vad_min_speech_ms,
            vad_max_speech_ms: initial_cfg.audio.vad_max_speech_ms,
            download_msg: String::new(),
            download_pct: 0.0,
            is_downloading: false,
            download_model_id: String::new(),
            translation_engine: initial_cfg.translation.engine.clone(),
            translation_llm_url: initial_cfg.translation.local_api_url.clone(),
            engine_message: String::new(),
            update_state: UpdateUi::Checking,
            update_progress: Arc::new(AtomicU8::new(0)),
            open_menu: None,
            advanced_tab: None,
            whisper_choice,
            hibiki_choice,
            audio_cfg: initial_cfg.audio.clone(),
            obs_cfg: initial_cfg.obs.clone(),
            source_status: HashMap::new(),
            loopback_devices: AudioDeviceManager::list_loopback_devices().into_iter().map(|d| d.name).collect(),
            name_inputs: HashMap::new(),
            _subscriptions: Vec::new(),
        };
        app.check_for_updates(cx);

        // Populate initial history if available
        let hist = app.state.history.blocking_read().clone();
        if !hist.is_empty() {
            app.history_entries = hist.into_iter().rev().collect();
            if let Some(first) = app.history_entries.first() {
                app.latest_source_text = first.original_text.clone();
                app.latest_trans_text = first.translated_text.clone();
                if app.configured_source_lang == "auto" {
                    app.latest_source_lang = first.source_lang.to_uppercase();
                } else {
                    app.latest_source_lang = app.configured_source_lang.to_uppercase();
                }
                app.latest_target_lang = app.configured_target_lang.to_uppercase();
                app.latest_stt_ms = first.stt_duration_ms;
                app.latest_trans_ms = first.translation_duration_ms;
            }
        }

        // Auto-start local Python ASR server if saved configuration uses a local catalog server model
        if initial_cfg.stt.engine_type == ENGINE_REMOTE
            && initial_cfg.stt.api_url.contains("127.0.0.1:8000")
            && initial_cfg.stt.model_id != "custom_api"
            && let Some(meta) = crate::stt::find_model(&initial_cfg.stt.model_id)
            && meta.auto_start_server
        {
            app.start_local_asr_server(&meta.default_model_name, cx);
        }

        // Start background high-frequency polling loop for volume & events
        let state_clone = app.state.clone();
        cx.spawn(async move |this, cx| {
            let mut event_rx = state_clone.subscribe_events();
            loop {
                // Poll every 50ms for smooth VU meter and instant subtitle updates
                cx.background_executor().timer(Duration::from_millis(50)).await;

                // Check for new broadcast pipeline events
                let mut new_events = Vec::new();
                loop {
                    match event_rx.try_recv() {
                        Ok(evt) => new_events.push(evt),
                        Err(tokio::sync::broadcast::error::TryRecvError::Lagged(_)) => continue,
                        Err(_) => break,
                    }
                }

                let vol = *state_clone.rms_rx.borrow();
                let rec = state_clone.is_recording.load(Ordering::Relaxed);
                let dl = state_clone.download_status.read().await.clone();
                let (engine, model_id, trans_engine, trans_url, src, tgt) = {
                    let cfg = state_clone.config.read().await;
                    (
                        cfg.stt.engine_type.clone(),
                        cfg.stt.model_id.clone(),
                        cfg.translation.engine.clone(),
                        cfg.translation.local_api_url.clone(),
                        cfg.stt.language.clone(),
                        cfg.translation.target_lang.clone(),
                    )
                };
                let engine_msg = state_clone.engine_message();
                let (audio_cfg, obs_cfg) = {
                    let cfg = state_clone.config.read().await;
                    (cfg.audio.clone(), cfg.obs.clone())
                };
                let sources = state_clone.audio_sources_status();

                let res = this.update(cx, |this, cx| {
                    // Redraw only when something visible changed (not 20 times a
                    // second while a game is running).
                    let mut changed = !new_events.is_empty();
                    macro_rules! sync {
                        ($field:expr, $value:expr) => {{
                            let value = $value;
                            if $field != value {
                                $field = value;
                                changed = true;
                            }
                        }};
                    }
                    sync!(this.audio_cfg, audio_cfg);
                    sync!(this.obs_cfg, obs_cfg);
                    if sources_differ(&this.source_status, &sources) {
                        changed = true;
                    }
                    this.source_status = sources;
                    if (this.current_volume - vol).abs() > 0.002 {
                        changed = true;
                    }
                    this.current_volume = vol;
                    sync!(this.is_recording, rec);
                    sync!(this.is_downloading, dl.is_downloading);
                    sync!(this.download_pct, dl.percent);
                    sync!(this.download_msg, dl.status_message.clone());
                    sync!(this.download_model_id, dl.model_id.clone());
                    // Keep the GUI in sync with changes made from the web UI / background tasks.
                    sync!(this.active_engine, engine);
                    sync!(this.active_model_id, model_id);
                    sync!(this.translation_engine, trans_engine);
                    sync!(this.translation_llm_url, trans_url);
                    if this.configured_source_lang != src || this.configured_target_lang != tgt {
                        this.configured_source_lang = src.clone();
                        this.configured_target_lang = tgt.clone();
                        this.latest_target_lang = tgt.to_uppercase();
                        changed = true;
                    }
                    sync!(this.engine_message, engine_msg);

                    for evt in new_events {
                        // Streaming partials only carry the stream being produced.
                        if !evt.is_streaming || !evt.original_text.is_empty() {
                            this.latest_source_text = evt.original_text.clone();
                        }
                        if !evt.is_streaming || !evt.translated_text.is_empty() {
                            this.latest_trans_text = evt.translated_text.clone();
                        }
                        if this.configured_source_lang == "auto" {
                            this.latest_source_lang = evt.source_lang.to_uppercase();
                        } else {
                            this.latest_source_lang = this.configured_source_lang.to_uppercase();
                        }
                        this.latest_target_lang = this.configured_target_lang.to_uppercase();
                        this.latest_stt_ms = evt.stt_duration_ms;
                        this.latest_trans_ms = evt.translation_duration_ms;
                        this.latest_model_used = evt.model_used.clone();

                        // Only insert final non-streaming events into persistent history
                        if !evt.is_streaming {
                            this.history_entries.insert(0, evt);
                            if this.history_entries.len() > 100 {
                                this.history_entries.pop();
                            }
                        }
                    }
                    if changed {
                        cx.notify();
                    }
                });

                if res.is_err() {
                    break;
                }
            }
        })
        .detach();

        app
    }

    // Look for a newer release (startup and "Vérifier" click). Read-only request to GitHub.
    fn check_for_updates(&mut self, cx: &mut Context<Self>) {
        self.update_state = UpdateUi::Checking;
        cx.notify();
        let handle = self.tokio_handle.clone();
        cx.spawn(async move |this, cx| {
            let res = handle
                .spawn(crate::updater::check_latest())
                .await
                .unwrap_or_else(|e| Err(e.to_string()));
            let _ = this.update(cx, |this, cx| {
                this.update_state = match res {
                    Ok(Some(info)) => UpdateUi::Available(info),
                    Ok(None) => UpdateUi::UpToDate,
                    Err(e) => {
                        tracing::warn!("Vérification des mises à jour : {}", e);
                        UpdateUi::Failed
                    }
                };
                cx.notify();
            });
        })
        .detach();
    }

    // Download + verify + launch the installer, then quit so it can replace the files (Windows).
    fn install_update(&mut self, cx: &mut Context<Self>) {
        let UpdateUi::Available(info) = &self.update_state else { return };
        let info = info.clone();
        self.update_state = UpdateUi::Downloading(info.clone());
        self.update_progress.store(0, Ordering::Relaxed);
        cx.notify();

        let handle = self.tokio_handle.clone();
        let progress = self.update_progress.clone();
        cx.spawn(async move |this, cx| {
            let handed = info.clone();
            let res = handle
                .spawn(async move {
                    let path = crate::updater::download(&info, progress).await?;
                    crate::updater::launch_installer(&path)
                })
                .await
                .unwrap_or_else(|e| Err(e.to_string()));
            let _ = this.update(cx, |this, cx| {
                match res {
                    Ok(()) if crate::updater::installs_silently() => {
                        tracing::info!("Installation de VoiceBridge {} : fermeture de l'application.", handed.version);
                        cx.quit();
                    }
                    Ok(()) => this.update_state = UpdateUi::Handed(handed),
                    Err(e) => {
                        tracing::warn!("Mise à jour : {}", e);
                        this.update_state = UpdateUi::Failed;
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn render_update_chip(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let current = crate::updater::CURRENT_VERSION;
        let release_page = match &self.update_state {
            UpdateUi::Handed(i) => Some(i.page_url.clone()),
            _ => None,
        };
        let (label, dot, clickable, install) = match &self.update_state {
            UpdateUi::Checking => (format!("v{current} · vérification…"), TEXT_DIM, false, false),
            UpdateUi::UpToDate => (format!("v{current} · à jour"), ACCENT_GREEN, true, false),
            UpdateUi::Available(i) => (format!("Mettre à jour vers v{}", i.version), ACCENT_YELLOW, true, true),
            UpdateUi::Downloading(i) => (
                format!("v{} · téléchargement {} %", i.version, self.update_progress.load(Ordering::Relaxed)),
                ACCENT_CYAN,
                false,
                false,
            ),
            UpdateUi::Handed(i) => (format!("v{} · terminez l'installation", i.version), ACCENT_CYAN, true, false),
            UpdateUi::Failed => (format!("v{current} · mise à jour impossible (réessayer)"), ACCENT_RED, true, false),
        };

        h_flex()
            .id("btn-update")
            // The title bar is a window drag area: block it so the click reaches us.
            .occlude()
            .gap_2()
            .items_center()
            .px_3()
            .py_1()
            .bg(if install { BG_CARD_HOVER } else { BG_CARD })
            .border_2()
            .border_color(if install { ACCENT_YELLOW } else { BORDER_DARK })
            .when(clickable, |el| {
                el.cursor_pointer()
                    .hover(|s| s.bg(BG_CARD_HOVER))
                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                        if install {
                            this.install_update(cx);
                        } else if let Some(url) = &release_page {
                            cx.open_url(url);
                        } else {
                            this.check_for_updates(cx);
                        }
                    }))
            })
            .child(div().size(px(8.)).bg(dot))
            .child(
                div()
                    .text_xs()
                    .font_medium()
                    .text_color(if install { TEXT_MAIN } else { TEXT_BODY })
                    .child(label),
            )
    }

    // Apply GPU / CPU hardware acceleration changes dynamically
    #[allow(clippy::too_many_arguments)]
    fn apply_gpu_settings(
        &mut self,
        use_gpu: bool,
        gpu_backend: String,
        gpu_device: i32,
        flash_attn: bool,
        n_threads: usize,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.use_gpu = use_gpu;
        self.gpu_backend = gpu_backend.clone();
        self.gpu_device = gpu_device;
        self.flash_attn = flash_attn;
        self.n_threads = n_threads;
        self.gpu_devices = list_gpu_devices();

        let target_label = crate::stt::active_hardware_summary(use_gpu, &gpu_backend, gpu_device);
        window.push_notification(
            Notification::info(format!(
                "Rechargement du moteur Whisper sur : {} ({} threads CPU)...",
                target_label, n_threads
            )),
            cx,
        );

        let state = self.state.clone();
        self.tokio_handle.spawn(async move {
            state
                .apply_hardware(use_gpu, gpu_backend, gpu_device, flash_attn, n_threads)
                .await;
        });

        cx.notify();
    }

    // Toggle speech capture pipeline
    fn toggle_recording(&mut self, _: &ClickEvent, _: &mut Window, cx: &mut Context<Self>) {
        let current = self.state.is_recording.load(Ordering::Relaxed);
        let next = !current;
        self.state.is_recording.store(next, Ordering::Relaxed);
        self.is_recording = next;
        cx.notify();
    }

    // Copy OBS Overlay URL to Clipboard
    fn copy_obs_url(&mut self, _: &ClickEvent, window: &mut Window, cx: &mut Context<Self>) {
        let port = self.state.http_port;
        let url = format!("http://127.0.0.1:{}/obs", port);
        cx.write_to_clipboard(ClipboardItem::new_string(url.clone()));
        window.push_notification(
            Notification::info(format!("Lien OBS copié : {}", url)),
            cx,
        );
    }

    // Copy Translation to Clipboard
    fn copy_translation(&mut self, _: &ClickEvent, window: &mut Window, cx: &mut Context<Self>) {
        if !self.latest_trans_text.is_empty() {
            cx.write_to_clipboard(ClipboardItem::new_string(self.latest_trans_text.clone()));
            window.push_notification(
                Notification::info("Traduction copiée dans le presse-papier !"),
                cx,
            );
        }
    }

    // Clear history
    fn clear_history(&mut self, _: &ClickEvent, _: &mut Window, cx: &mut Context<Self>) {
        self.history_entries.clear();
        self.state.history.blocking_write().clear();
        cx.notify();
    }

    // Export history to SRT
    fn export_srt(&mut self, _: &ClickEvent, window: &mut Window, cx: &mut Context<Self>) {
        let entries: Vec<SrtEntry> = self
            .history_entries
            .iter()
            .rev()
            .map(|e| SrtEntry {
                clock: e.timestamp.clone(),
                original: e.original_text.clone(),
                translated: e.translated_text.clone(),
            })
            .collect();
        if entries.is_empty() {
            window.push_notification(Notification::info("Rien à exporter pour le moment."), cx);
            return;
        }
        let name = format!("VoiceBridge-{}.srt", chrono::Local::now().format("%Y-%m-%d_%H-%M"));
        let out_path = export_dir().join(name);
        match std::fs::write(&out_path, build_srt(&entries)) {
            Ok(()) => {
                window.push_notification(
                    Notification::info(format!("Sous-titres enregistrés : {}", out_path.display())),
                    cx,
                );
                cx.reveal_path(&out_path);
            }
            Err(e) => {
                window.push_notification(Notification::error(format!("Export SRT impossible : {e}")), cx);
            }
        }
    }

    // Send Test Subtitle to OBS
    fn send_test_subtitle(&mut self, _: &ClickEvent, window: &mut Window, cx: &mut Context<Self>) {
        let state = self.state.clone();
        self.tokio_handle.spawn(async move {
            let evt = PipelineEvent::new(
                "Bonjour ! Ceci est un test de sous-titrage en direct pour OBS Studio.".to_string(),
                "Hello! This is a live subtitle test for OBS Studio.".to_string(),
                None,
                "fr".to_string(),
                "en".to_string(),
                180,
                85,
                "Whisper-Turbo".to_string(),
            );
            state.add_event(evt).await;
        });

        window.push_notification(
            Notification::info("Sous-titre de test envoyé vers OBS Studio !"),
            cx,
        );
    }

    // Start Python Local Server in background (tracked child process)
    fn start_local_asr_server(&mut self, model_name: &str, cx: &mut Context<Self>) {
        {
            let mut guard = self.local_asr_child.lock().unwrap();
            if let Some(mut old_child) = guard.take() {
                terminate_asr_child(&mut old_child);
            }
        }

        let (py_bin, py_prefix_args) = resolve_python_command();
        let script_path = resolve_asr_script_path();
        let mut cmd = std::process::Command::new(&py_bin);
        cmd.args(&py_prefix_args)
            .env(
                "PYTHONWARNINGS",
                "ignore::UserWarning:multiprocessing.resource_tracker",
            )
            .arg(&script_path)
            .arg(model_name);

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        match cmd.spawn() {
            Ok(child) => {
                let mut guard = self.local_asr_child.lock().unwrap();
                *guard = Some(child);
                self.local_server_status = format!("En ligne (Port 8000) — {}", model_name);
                tracing::info!(
                    "Serveur ASR local démarré ({}) avec le modèle: {}",
                    py_bin,
                    model_name
                );
            }
            Err(e) => {
                self.local_server_status = format!("Erreur: {}", e);
                tracing::error!(
                    "Impossible de lancer {} {}: {}",
                    py_bin,
                    script_path.display(),
                    e
                );
            }
        }
        cx.notify();
    }

    // Stop Python Local Server
    fn stop_local_asr_server(&mut self, cx: &mut Context<Self>) {
        let mut guard = self.local_asr_child.lock().unwrap();
        if let Some(mut child) = guard.take() {
            terminate_asr_child(&mut child);
            tracing::info!("Serveur ASR local arrêté proprement.");
        }
        self.local_server_status = "Arrêté (Économie CPU/RAM)".to_string();
        cx.notify();
    }

    // Switch Whisper Local Model
    /// Activate (and download first if needed) a local model: Whisper, Kyutai STT,
    /// Hibiki or MADLAD-400. Shared logic with the web UI lives in `controller.rs`.
    fn activate_local_model(&mut self, meta: ModelMetadata, window: &mut Window, cx: &mut Context<Self>) {
        if meta.kind != KIND_TRANSLATION {
            // Free the CPU/GPU used by the optional Python ASR server.
            self.stop_local_asr_server(cx);
        }
        let installed = is_model_installed(&meta);
        window.push_notification(
            Notification::info(if installed {
                format!("Activation de {}...", meta.name)
            } else {
                format!("Téléchargement de {} ({} Mo)...", meta.name, meta.file_size_mb)
            }),
            cx,
        );
        let state = self.state.clone();
        let id = meta.id.clone();
        self.tokio_handle.spawn(async move {
            let outcome = state.activate_model(&id, None, None).await;
            state.set_engine_message(outcome.message);
        });
        if !installed {
            self.is_downloading = true;
        }
        cx.notify();
    }

    // Switch to Server Model (automatically starts local ASR server)
    fn switch_to_server_model(&mut self, meta: ModelMetadata, window: &mut Window, cx: &mut Context<Self>) {
        let model_name = meta.default_model_name.clone();
        let display_name = meta.name.clone();
        let model_id = meta.id.clone();
        let api_url = if meta.default_api_url.is_empty() {
            "http://127.0.0.1:8000/v1/audio/transcriptions".to_string()
        } else {
            meta.default_api_url.clone()
        };

        // Start the bundled faster-whisper server only for the models it really serves;
        // other server models require the user's own local server.
        let auto_start = meta.auto_start_server;
        if auto_start {
            self.start_local_asr_server(&model_name, cx);
        }

        let state = self.state.clone();
        let url_clone = api_url.clone();
        self.tokio_handle.spawn(async move {
            // The Python server needs a few seconds (model load) before answering.
            let started = std::time::Instant::now();
            loop {
                let outcome = state.activate_model(&model_id, Some(url_clone.clone()), None).await;
                if outcome.success || started.elapsed() > Duration::from_secs(90) {
                    state.set_engine_message(outcome.message);
                    break;
                }
                tokio::time::sleep(Duration::from_secs(2)).await;
            }
        });

        self.api_url_input = api_url;
        window.push_notification(
            Notification::info(if auto_start {
                format!("Démarrage du serveur ASR local pour {}...", display_name)
            } else {
                format!("Connexion à votre serveur local pour {} (127.0.0.1:8000)...", display_name)
            }),
            cx,
        );
        cx.notify();
    }

    // Switch to a local Speaches / faster-whisper server
    #[allow(dead_code)]
    fn switch_remote_asr(&mut self, url: String, key: Option<String>, window: &mut Window, cx: &mut Context<Self>) {
        if let Err(e) = crate::netpolicy::ensure_local_endpoint(&url) {
            window.push_notification(Notification::error(e), cx);
            return;
        }
        let state = self.state.clone();
        self.tokio_handle.spawn(async move {
            let outcome = state.use_local_asr_server(url, key).await;
            state.set_engine_message(outcome.message);
        });
        window.push_notification(
            Notification::info("Connexion au serveur ASR local..."),
            cx,
        );
        cx.notify();
    }

    // Select the translation engine
    fn set_translation_engine(&mut self, engine: &str, window: &mut Window, cx: &mut Context<Self>) {
        let state = self.state.clone();
        let engine = engine.to_string();
        self.translation_engine = engine.clone();
        window.push_notification(Notification::info("Changement du moteur de traduction..."), cx);
        self.tokio_handle.spawn(async move {
            let outcome = state.set_translation_engine(&engine).await;
            state.set_engine_message(outcome.message);
        });
        cx.notify();
    }

    // Test Server Connection
    #[allow(dead_code)]
    fn test_server_connection(&mut self, url: String, key: Option<String>, window: &mut Window, cx: &mut Context<Self>) {
        let client = crate::stt::RemoteAsrClient::new();
        let url_clone = url.clone();

        window.push_notification(
            Notification::info("Test de connexion au serveur ASR en cours..."),
            cx,
        );

        self.tokio_handle.spawn(async move {
            let res = client.health_check(&url_clone, key.as_deref()).await;
            if res {
                tracing::info!("Connexion au serveur ASR réussie !");
            } else {
                tracing::warn!("Échec de connexion au serveur ASR.");
            }
        });

        cx.notify();
    }

    // Start Python Local Server in background
    #[allow(dead_code)]
    fn start_local_server(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.start_local_asr_server("Systran/faster-whisper-base", cx);
        window.push_notification(
            Notification::info("Serveur ASR local démarré sur http://127.0.0.1:8000"),
            cx,
        );
    }

    // Set Translation Languages
    fn set_languages(&mut self, source: String, target: String, cx: &mut Context<Self>) {
        let state = self.state.clone();
        let src = source.clone();
        let tgt = target.clone();

        self.configured_source_lang = source.clone();
        self.configured_target_lang = target.clone();
        self.latest_source_lang = if source == "auto" { "AUTO".to_string() } else { source.to_uppercase() };
        self.latest_target_lang = target.to_uppercase();

        self.tokio_handle.spawn(async move {
            state.set_languages(&src, &tgt).await;
            tracing::info!("Langues mises à jour : source='{}', cible='{}'", src, tgt);
        });

        cx.notify();
    }

    // ═══════════════════════════════════════════════════════════════
    // SHARED UI PIECES
    // ═══════════════════════════════════════════════════════════════
    fn mono(&self, cx: &Context<Self>) -> SharedString {
        cx.theme().mono_font_family.clone()
    }

    fn model_meta(&self, id: &str) -> Option<&ModelMetadata> {
        self.models_catalog.iter().find(|m| m.id == id)
    }

    fn is_model_active(&self, meta: &ModelMetadata) -> bool {
        if meta.kind == KIND_TRANSLATION {
            self.translation_engine == ENGINE_MADLAD
        } else {
            self.active_model_id == meta.id && self.active_engine == meta.default_engine
        }
    }

    /// Plain-language name of the current listening mode.
    fn mode_label(&self) -> &'static str {
        match self.active_engine.as_str() {
            e if e == ENGINE_KYUTAI => "Temps réel",
            e if e == ENGINE_HIBIKI => "Traduction simultanée",
            e if e == ENGINE_REMOTE => "Serveur local",
            _ => "Haute précision",
        }
    }

    fn gpu_in_use(&self) -> bool {
        self.use_gpu && crate::stt::has_compiled_gpu_backend()
    }

    fn close_menu_listener(
        &self,
        key: &'static str,
        cx: &mut Context<Self>,
    ) -> impl Fn(&MouseDownEvent, &mut Window, &mut App) + 'static {
        cx.listener(move |this, _: &MouseDownEvent, _, cx| {
            if this.open_menu == Some(key) {
                this.open_menu = None;
                cx.notify();
            }
        })
    }

    /// Floating list shown under the element it is attached to.
    fn render_menu_panel(&self, key: &'static str, items: Vec<MenuItem>, min_w: f32, cx: &mut Context<Self>) -> AnyElement {
        let mono = self.mono(cx);
        let close = self.close_menu_listener(key, cx);
        let empty = items.is_empty();
        let panel = deferred(
            anchored().snap_to_window_with_margin(px(8.)).child(
                v_flex()
                    .id(SharedString::from(format!("menu-panel-{key}")))
                    .occlude()
                    .mt_1()
                    .min_w(px(min_w))
                    .max_h(px(380.))
                    .overflow_y_scroll()
                    .p_1()
                    .gap_0p5()
                    .bg(WHITE)
                    .border_2()
                    .border_color(INK)
                    .shadow(hard_shadow(4.))
                    .on_mouse_down_out(close)
                    .when(empty, |el| {
                        el.child(div().px_2p5().py_2().text_sm().text_color(TEXT_MUTED).child("Rien d'autre à ajouter pour le moment."))
                    })
                    .children(items.into_iter().map(|item| {
                        let sel = item.selected;
                        h_flex()
                            .id(SharedString::from(format!("menu-{key}-{}", item.id)))
                            .items_center()
                            .gap_2()
                            .px_2p5()
                            .py_1p5()
                            .cursor_pointer()
                            .bg(if sel { BLUE_TINT } else { WHITE })
                            .hover(|s| s.bg(if sel { BLUE_TINT } else { PAPER }))
                            .on_click(item.on_pick)
                            .child(
                                div()
                                    .w(px(14.))
                                    .text_sm()
                                    .font_semibold()
                                    .text_color(BLUE)
                                    .child(if sel { "✓" } else { "" }),
                            )
                            .child(
                                v_flex()
                                    .flex_1()
                                    .min_w_0()
                                    .child(
                                        div()
                                            .text_sm()
                                            .font_semibold()
                                            .text_color(if sel { BLUE } else { INK })
                                            .child(item.title),
                                    )
                                    .when(!item.hint.is_empty(), |el| {
                                        el.child(div().text_xs().text_color(TEXT_MUTED).child(item.hint))
                                    }),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .font_family(mono.clone())
                                    .text_color(TEXT_MUTED)
                                    .child(item.right),
                            )
                    })),
            ),
        )
        .with_priority(1);
        div().h_0().child(panel).into_any_element()
    }

    /// A select box that opens a floating list under itself.
    fn render_dropdown(
        &self,
        key: &'static str,
        label: String,
        items: Vec<MenuItem>,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let open = self.open_menu == Some(key);
        v_flex()
            .min_w(px(190.))
            .child(
                h_flex()
                    .id(SharedString::from(format!("select-{key}")))
                    .justify_between()
                    .items_center()
                    .gap_3()
                    .px_3()
                    .py_1p5()
                    .bg(WHITE)
                    .border_2()
                    .border_color(if open { BLUE } else { INK })
                    .cursor_pointer()
                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                        this.open_menu = Some(key);
                        cx.notify();
                    }))
                    .child(div().text_sm().font_medium().text_color(INK).truncate().child(label))
                    .child(div().text_xs().text_color(INK).child(if open { "▴" } else { "▾" })),
            )
            .when(open, |this| this.child(self.render_menu_panel(key, items, 280., cx)))
    }

    /// Gear in the title bar: shortcuts to the less common settings.
    fn render_settings_button(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let open = self.open_menu == Some("settings");
        let port = self.state.http_port;
        let item = |id: &str, title: &str, hint: &str, right: String, on_pick: ClickFn| MenuItem {
            id: id.to_string(),
            title: title.to_string(),
            hint: hint.to_string(),
            right,
            selected: false,
            on_pick,
        };
        let items = vec![
            item(
                "advanced",
                "Paramètres avancés",
                "Moteur de calcul, threads, autres modèles",
                String::new(),
                Box::new(cx.listener(|this, _: &ClickEvent, _, cx| {
                    this.open_tab(GuiTab::Modeles, Some(GuiTab::Modeles), cx);
                })),
            ),
            item(
                "sources",
                "Sources audio",
                "Micros, câbles virtuels, son de l'ordinateur",
                String::new(),
                Box::new(cx.listener(|this, _: &ClickEvent, _, cx| {
                    this.refresh_devices();
                    this.open_tab(GuiTab::AudioVad, None, cx);
                })),
            ),
            item(
                "overlay",
                "Personnaliser l'incrustation",
                "Style, taille et position des sous-titres OBS",
                String::new(),
                Box::new(cx.listener(|this, _: &ClickEvent, _, cx| {
                    this.open_tab(GuiTab::Incrustation, None, cx);
                })),
            ),
            item(
                "web",
                "Ouvrir l'interface web",
                "Régler VoiceBridge depuis le navigateur",
                format!(":{port}"),
                Box::new(cx.listener(move |this, _: &ClickEvent, _, cx| {
                    this.open_menu = None;
                    cx.open_url(&format!("http://127.0.0.1:{port}"));
                    cx.notify();
                })),
            ),
            item(
                "models-dir",
                "Ouvrir le dossier des modèles",
                "Voir la place utilisée sur le disque",
                String::new(),
                Box::new(cx.listener(|this, _: &ClickEvent, _, cx| {
                    this.open_menu = None;
                    let dir = std::env::current_dir().unwrap_or_default().join("models");
                    let _ = std::fs::create_dir_all(&dir);
                    cx.open_with_system(&dir);
                    cx.notify();
                })),
            ),
            item(
                "update",
                "Rechercher une mise à jour",
                "",
                format!("v{}", crate::updater::CURRENT_VERSION),
                Box::new(cx.listener(|this, _: &ClickEvent, _, cx| {
                    this.open_menu = None;
                    this.check_for_updates(cx);
                    cx.notify();
                })),
            ),
        ];

        v_flex()
            .child(
                div()
                    .id("btn-settings")
                    // The title bar is a window drag area: block it so the click reaches us.
                    .occlude()
                    .p_1()
                    .cursor_pointer()
                    .when(open, |el| el.bg(BLUE_DARK))
                    .hover(|s| s.bg(BLUE_DARK))
                    .when(!open, |el| el.tooltip(|window, cx| Tooltip::new("Réglages").build(window, cx)))
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                        this.open_menu = if this.open_menu == Some("settings") { None } else { Some("settings") };
                        cx.notify();
                    }))
                    .child(Icon::new(IconName::Settings).small().text_color(WHITE)),
            )
            .when(open, |el| el.child(self.render_menu_panel("settings", items, 300., cx)))
    }

    fn open_tab(&mut self, tab: GuiTab, advanced: Option<GuiTab>, cx: &mut Context<Self>) {
        self.active_tab = tab;
        self.advanced_tab = advanced;
        self.open_menu = None;
        cx.notify();
    }

    fn refresh_devices(&mut self) {
        self.available_devices = AudioDeviceManager::list_input_devices().into_iter().map(|d| d.name).collect();
        self.loopback_devices = AudioDeviceManager::list_loopback_devices().into_iter().map(|d| d.name).collect();
    }

    fn render_back_header(&self, title: &'static str, cx: &mut Context<Self>) -> impl IntoElement {
        h_flex()
            .gap_2()
            .items_center()
            .child(
                div()
                    .id("btn-back")
                    .cursor_pointer()
                    .text_sm()
                    .font_semibold()
                    .text_color(BLUE)
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                        this.advanced_tab = None;
                        cx.notify();
                    }))
                    .child("‹ Retour"),
            )
            .child(div().text_sm().text_color(TEXT_DIM).child("·"))
            .child(div().text_sm().text_color(TEXT_MUTED).child(format!("{title} — paramètres avancés")))
    }

    fn render_advanced_row(&self, tab: GuiTab, hint: &'static str, cx: &mut Context<Self>) -> impl IntoElement {
        h_flex()
            .id("btn-advanced")
            .w_full()
            .justify_between()
            .items_center()
            .px_5()
            .py_4()
            .border_2()
            .border_dashed()
            .border_color(GREY_DARK)
            .cursor_pointer()
            .hover(|s| s.bg(WHITE))
            .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                this.advanced_tab = Some(tab);
                this.open_menu = None;
                cx.notify();
            }))
            .child(
                v_flex()
                    .gap_0p5()
                    .child(div().text_sm().font_semibold().text_color(INK).child("Paramètres avancés"))
                    .child(div().text_xs().text_color(TEXT_MUTED).child(hint)),
            )
            .child(div().text_base().text_color(INK).child("›"))
    }

    // ═══════════════════════════════════════════════════════════════
    // RENDER: TOP TITLEBAR
    // ═══════════════════════════════════════════════════════════════
    fn render_titlebar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let engine_label = format!(
            "{} · {}",
            self.mode_label(),
            if self.gpu_in_use() { "Carte graphique" } else { "Processeur" }
        );

        TitleBar::new()
            .bg(BLUE)
            .border_b_2()
            .border_color(INK)
            .child(
                h_flex()
                    .size_full()
                    .items_center()
                    .justify_between()
                    .px_4()
                    .child(
                        h_flex()
                            .gap_2p5()
                            .items_center()
                            .child(img("docs/logo.png").size(px(22.)))
                            .child(div().text_base().font_semibold().text_color(WHITE).child("VoiceBridge")),
                    )
                    .child(
                        h_flex()
                            .gap_2()
                            .items_center()
                            .child(div().size(px(6.)).bg(WHITE))
                            .child(div().text_xs().font_medium().text_color(WHITE).child(engine_label)),
                    )
                    .child(
                        h_flex()
                            .gap_3()
                            .items_center()
                            .child(self.render_update_chip(cx))
                            .child(self.render_settings_button(cx)),
                    ),
            )
    }

    // ═══════════════════════════════════════════════════════════════
    // RENDER: SUB-HEADER ACTION ROW
    // ═══════════════════════════════════════════════════════════════
    fn render_action_row(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let is_rec = self.is_recording;
        let vol = (self.current_volume * 100.0).clamp(0.0, 100.0);
        let heights = [
            4.0 + (vol * 0.12).min(10.0),
            6.0 + (vol * 0.16).min(12.0),
            8.0 + (vol * 0.20).min(14.0),
            5.0 + (vol * 0.14).min(11.0),
            7.0 + (vol * 0.18).min(13.0),
        ];

        h_flex()
            .w_full()
            .items_center()
            .justify_between()
            .px_6()
            .py_3()
            .bg(PAPER)
            .border_b_2()
            .border_color(INK)
            .child(
                h_flex()
                    .gap_3()
                    .items_center()
                    .child(
                        div()
                            .size(px(38.))
                            .bg(WHITE)
                            .border_2()
                            .border_color(INK)
                            .flex()
                            .items_center()
                            .justify_center()
                            .child(Icon::new(IconName::Mic).small().text_color(INK)),
                    )
                    .child(
                        v_flex()
                            .gap_1()
                            .child(
                                h_flex()
                                    .gap_2()
                                    .items_center()
                                    .child(
                                        div()
                                            .text_sm()
                                            .font_semibold()
                                            .text_color(if is_rec { INK } else { TEXT_MUTED })
                                            .child(if is_rec { "Écoute en cours" } else { "En pause" }),
                                    )
                                    .child(div().size(px(6.)).bg(if is_rec { BLUE } else { GREY_DARK })),
                            )
                            .child(
                                h_flex()
                                    .items_end()
                                    .gap(px(3.))
                                    .h(px(14.))
                                    .children(heights.into_iter().map(|h| {
                                        div().w(px(3.)).h(px(h)).bg(if is_rec { BLUE } else { GREY_DARK })
                                    })),
                            ),
                    ),
            )
            .child(
                btn(
                    "btn-toggle-rec",
                    if is_rec { "Arrêter" } else { "Démarrer l'écoute" },
                    if is_rec { Btn::Danger } else { Btn::Primary },
                )
                .px_6()
                .on_click(cx.listener(Self::toggle_recording)),
            )
            .child(
                btn("btn-copy-obs", "Lien OBS", Btn::Ghost)
                    .child(Icon::new(IconName::Copy).small().text_color(INK))
                    .flex_row_reverse()
                    .on_click(cx.listener(Self::copy_obs_url)),
            )
    }

    // ═══════════════════════════════════════════════════════════════
    // RENDER: TABS NAVIGATION BAR
    // ═══════════════════════════════════════════════════════════════
    fn render_tabs_bar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let tabs = [
            (GuiTab::Direct, "Direct"),
            (GuiTab::Modeles, "Modèles"),
            (GuiTab::Langues, "Langues"),
            (GuiTab::AudioVad, "Audio"),
            (GuiTab::Incrustation, "Incrustation"),
        ];

        h_flex().w_full().px_6().pt_4().pb_1().child(
            h_flex()
                .items_center()
                .p_1()
                .gap_1()
                .bg(PAPER)
                .border_2()
                .border_color(INK)
                .children(tabs.into_iter().map(|(tab, label)| {
                    let is_active = self.active_tab == tab;
                    div()
                        .id(SharedString::from(format!("tab-btn-{}", label)))
                        .cursor_pointer()
                        .px_4()
                        .py_1()
                        .text_sm()
                        .font_medium()
                        .border_2()
                        .map(|this| {
                            if is_active {
                                this.bg(WHITE).border_color(INK).text_color(INK)
                            } else {
                                this.border_color(TRANSPARENT)
                                    .text_color(TEXT_MUTED)
                                    .hover(|s| s.text_color(INK))
                            }
                        })
                        .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                            if tab == GuiTab::AudioVad {
                                this.refresh_devices();
                            }
                            this.open_tab(tab, None, cx);
                        }))
                        .child(label)
                })),
        )
    }

    // ═══════════════════════════════════════════════════════════════
    // TAB: DIRECT
    // ═══════════════════════════════════════════════════════════════
    fn render_live_card(
        &self,
        lang: String,
        title: &'static str,
        ms: u128,
        text: String,
        footer: AnyElement,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let mono = self.mono(cx);
        v_flex()
            .flex_1()
            .w(relative(0.5))
            .min_w_0()
            .h(px(220.))
            .overflow_hidden()
            .bg(WHITE)
            .border_2()
            .border_color(INK)
            .shadow(hard_shadow(4.))
            .p_5()
            .justify_between()
            .child(
                h_flex()
                    .items_center()
                    .justify_between()
                    .child(
                        h_flex()
                            .gap_2()
                            .items_center()
                            .child(div().px_2().py_0p5().bg(GREY).text_xs().font_bold().text_color(INK).child(lang))
                            .child(div().text_sm().text_color(TEXT_MUTED).child(title)),
                    )
                    .child(div().text_xs().text_color(TEXT_MUTED).font_family(mono).child(format!("{} ms", ms))),
            )
            .child(
                div()
                    .flex_1()
                    .w_full()
                    .min_w_0()
                    .min_h_0()
                    .my_1()
                    .overflow_y_scrollbar()
                    .child(
                        div()
                            .w_full()
                            .min_w_0()
                            .whitespace_normal()
                            .font_medium()
                            .text_color(INK)
                            .map(|this| {
                                let len = text.chars().count();
                                if len > 120 {
                                    this.text_sm().line_height(px(20.))
                                } else if len > 60 {
                                    this.text_base().line_height(px(24.))
                                } else if len > 30 {
                                    this.text_lg().line_height(px(28.))
                                } else {
                                    this.text_2xl().line_height(px(34.))
                                }
                            })
                            .child(text),
                    ),
            )
            .child(footer)
    }

    fn render_direct_tab(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let count_str = format!("{} entrées", self.history_entries.len());
        let mono = self.mono(cx);

        let source_footer = v_flex()
            .w_full()
            .gap_3()
            .child(div().w_full().h(px(1.)).bg(GREY))
            .child(
                h_flex()
                    .items_center()
                    .justify_between()
                    .child(
                        h_flex()
                            .gap_2()
                            .items_center()
                            .child(div().size(px(6.)).bg(INK))
                            .child(div().text_xs().text_color(INK).child(if self.latest_model_used.is_empty() {
                                "En écoute".to_string()
                            } else {
                                self.latest_model_used.clone()
                            })),
                    )
                    .child(div().text_xs().text_color(TEXT_MUTED).child(if self.configured_source_lang == "auto" {
                        format!("Source : auto ({})", self.latest_source_lang)
                    } else {
                        format!("Source : {}", self.configured_source_lang.to_uppercase())
                    })),
            )
            .into_any_element();

        let target_footer = h_flex()
            .items_center()
            .justify_between()
            .child(
                div()
                    .text_xs()
                    .text_color(TEXT_MUTED)
                    .child(format!("Cible : {} · OBS synchronisé", self.configured_target_lang.to_uppercase())),
            )
            .child(
                h_flex()
                    .gap_1()
                    .items_center()
                    .child(
                        div()
                            .id("btn-speak")
                            .p_1()
                            .cursor_pointer()
                            .hover(|s| s.bg(PAPER))
                            .child(Icon::new(IconName::Volume2).small().text_color(INK)),
                    )
                    .child(
                        div()
                            .id("btn-copy-trans")
                            .p_1()
                            .cursor_pointer()
                            .hover(|s| s.bg(PAPER))
                            .on_click(cx.listener(Self::copy_translation))
                            .child(Icon::new(IconName::Copy).small().text_color(INK)),
                    ),
            )
            .into_any_element();

        v_flex()
            .size_full()
            .gap_5()
            .p_6()
            .child(
                h_flex()
                    .w_full()
                    .gap_5()
                    .child(self.render_live_card(
                        self.latest_source_lang.clone(),
                        "Voix captée",
                        self.latest_stt_ms,
                        self.latest_source_text.clone(),
                        source_footer,
                        cx,
                    ))
                    .child(self.render_live_card(
                        self.latest_target_lang.clone(),
                        "Traduction",
                        self.latest_trans_ms,
                        self.latest_trans_text.clone(),
                        target_footer,
                        cx,
                    )),
            )
            .child(
                v_flex()
                    .flex_1()
                    .min_h(px(200.))
                    .bg(WHITE)
                    .border_2()
                    .border_color(INK)
                    .shadow(hard_shadow(4.))
                    .p_4()
                    .gap_3()
                    .child(
                        h_flex()
                            .items_center()
                            .justify_between()
                            .child(
                                h_flex()
                                    .gap_3()
                                    .items_center()
                                    .child(div().text_sm().font_semibold().text_color(INK).child("Historique"))
                                    .child(div().px_2().py_0p5().bg(GREY).text_xs().text_color(INK).child(count_str)),
                            )
                            .child(
                                h_flex()
                                    .gap_2()
                                    .items_center()
                                    .child(
                                        btn_sm("btn-export-srt", "SRT", Btn::Neutral)
                                            .child(Icon::new(IconName::Download).xsmall().text_color(INK))
                                            .flex_row_reverse()
                                            .on_click(cx.listener(Self::export_srt)),
                                    )
                                    .child(btn_sm("btn-clear-hist", "Effacer", Btn::Neutral).on_click(cx.listener(Self::clear_history))),
                            ),
                    )
                    .child(
                        div().flex_1().min_h_0().child(
                            v_flex()
                                .size_full()
                                .gap_2()
                                .overflow_y_scrollbar()
                                .when(self.history_entries.is_empty(), |this| {
                                    this.items_center().justify_center().py_8().child(
                                        div().text_xs().text_color(TEXT_MUTED).child("Aucune transcription pour le moment."),
                                    )
                                })
                                .children(self.history_entries.iter().map(|entry| {
                                    let duration_sec = (entry.total_duration_ms as f64) / 1000.0;
                                    h_flex()
                                        .w_full()
                                        .items_start()
                                        .justify_between()
                                        .gap_4()
                                        .px_4()
                                        .py_3()
                                        .bg(PAPER)
                                        .border_1()
                                        .border_color(GREY)
                                        .child(
                                            div()
                                                .w(px(68.))
                                                .flex_shrink_0()
                                                .pt(px(2.))
                                                .text_xs()
                                                .font_family(mono.clone())
                                                .text_color(TEXT_MUTED)
                                                .child(entry.timestamp.clone()),
                                        )
                                        .child(
                                            v_flex()
                                                .flex_1()
                                                .min_w_0()
                                                .gap_1()
                                                .child(
                                                    div()
                                                        .w_full()
                                                        .min_w_0()
                                                        .whitespace_normal()
                                                        .text_sm()
                                                        .font_medium()
                                                        .text_color(INK)
                                                        .line_height(px(20.))
                                                        .child(entry.original_text.clone()),
                                                )
                                                .child(
                                                    h_flex()
                                                        .w_full()
                                                        .min_w_0()
                                                        .items_start()
                                                        .gap_1p5()
                                                        .child(div().flex_shrink_0().pt(px(2.)).text_xs().text_color(BLUE).child("→"))
                                                        .child(
                                                            div()
                                                                .flex_1()
                                                                .min_w_0()
                                                                .whitespace_normal()
                                                                .text_sm()
                                                                .text_color(BLUE)
                                                                .line_height(px(20.))
                                                                .child(entry.translated_text.clone()),
                                                        ),
                                                ),
                                        )
                                        .child(
                                            div()
                                                .flex_shrink_0()
                                                .pt(px(2.))
                                                .text_xs()
                                                .text_color(TEXT_MUTED)
                                                .font_family(mono.clone())
                                                .child(format!("{:.1}s", duration_sec)),
                                        )
                                })),
                        ),
                    ),
            )
    }

    // ═══════════════════════════════════════════════════════════════
    // TAB: MODÈLES
    // ═══════════════════════════════════════════════════════════════
    fn render_modeles_tab(&self, cx: &mut Context<Self>) -> impl IntoElement {
        if self.advanced_tab == Some(GuiTab::Modeles) {
            return self.render_modeles_advanced(cx).into_any_element();
        }

        let modes: [(&str, &str, &str, bool); 3] = [
            (
                "realtime",
                "Temps réel",
                "Les mots s'affichent pendant que vous parlez.",
                self.active_engine == ENGINE_KYUTAI,
            ),
            (
                "precise",
                "Haute précision",
                "Attend la fin de la phrase, texte plus fiable.",
                self.active_engine == ENGINE_WHISPER || self.active_engine == ENGINE_REMOTE,
            ),
            (
                "simultaneous",
                "Traduction simultanée",
                "Traduit votre voix du français vers l'anglais.",
                self.active_engine == ENGINE_HIBIKI,
            ),
        ];

        let gpu_available = crate::stt::has_compiled_gpu_backend();
        let gpu_hint = if !gpu_available {
            "Non disponible dans cette version".to_string()
        } else if let Some(gpu) = self.gpu_devices.first() {
            format!("{} détectée", gpu.description)
        } else {
            "Aucune carte graphique détectée".to_string()
        };
        let gpu_on = self.gpu_in_use();
        let (cur_dev, cur_flash, cur_threads) = (self.gpu_device, self.flash_attn, self.n_threads);

        v_flex()
            .size_full()
            .p_6()
            .gap_5()
            .overflow_y_scrollbar()
            .child(
                card()
                    .child(title_with_info(
                        "Mode d'écoute",
                        "info-mode",
                        "Temps réel : idéal pour le direct. Haute précision : meilleur pour les enregistrements et les mots techniques. Traduction simultanée : traduit directement la voix.",
                    ))
                    .child(h_flex().items_stretch().gap_3().children(modes.into_iter().map(|(key, title, hint, sel)| {
                        option_card(SharedString::from(format!("mode-{key}")), title, hint, sel).on_click(cx.listener(
                            move |this, _: &ClickEvent, window, cx| {
                                let id = match key {
                                    "realtime" => KYUTAI_STT_MODEL_ID.to_string(),
                                    "precise" => this.whisper_choice.clone(),
                                    _ => this.hibiki_choice.clone(),
                                };
                                if let Some(meta) = this.model_meta(&id).cloned() {
                                    if !this.is_model_active(&meta) {
                                        this.activate_local_model(meta, window, cx);
                                    }
                                }
                            },
                        ))
                    }))),
            )
            .when(!self.engine_message.is_empty(), |this| {
                this.child(
                    div()
                        .px_4()
                        .py_2()
                        .bg(WHITE)
                        .border_1()
                        .border_color(GREY_DARK)
                        .text_xs()
                        .text_color(INK)
                        .child(self.engine_message.clone()),
                )
            })
            .child(
                card()
                    .gap_3()
                    .child(title_with_info(
                        "Modèles",
                        "info-models",
                        "Chaque mode utilise un modèle installé sur votre ordinateur. Téléchargez-le une fois, il fonctionne ensuite hors ligne.",
                    ))
                    .child(self.render_model_line("Temps réel", "Kyutai · français et anglais", KYUTAI_STT_MODEL_ID, None, cx))
                    .child({
                        let items = self.choice_items("whisper", WHISPER_CHOICES, &self.whisper_choice.clone(), cx);
                        let label = self.choice_label(WHISPER_CHOICES, &self.whisper_choice);
                        let dropdown = self.render_dropdown("whisper", label, items, cx).into_any_element();
                        self.render_model_line("Haute précision", "Whisper · 99 langues", &self.whisper_choice.clone(), Some(dropdown), cx)
                    })
                    .child({
                        let items = self.choice_items("hibiki", HIBIKI_CHOICES, &self.hibiki_choice.clone(), cx);
                        let label = self.choice_label(HIBIKI_CHOICES, &self.hibiki_choice);
                        let dropdown = self.render_dropdown("hibiki", label, items, cx).into_any_element();
                        self.render_model_line("Traduction simultanée", "Hibiki · français vers anglais", &self.hibiki_choice.clone(), Some(dropdown), cx)
                    })
                    .child(self.render_model_line(
                        "Traduction de texte",
                        "MADLAD · 400 langues",
                        crate::stt::models::MADLAD_MODEL_ID,
                        None,
                        cx,
                    )),
            )
            .child(
                card()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .child(
                        v_flex()
                            .gap_0p5()
                            .child(title_with_info(
                                "Utiliser la carte graphique",
                                "info-gpu",
                                "Beaucoup plus rapide. Désactivez seulement en cas de problème d'affichage ou de pilote.",
                            ))
                            .child(div().text_xs().text_color(TEXT_MUTED).child(gpu_hint)),
                    )
                    .child(toggle("toggle-gpu", gpu_on).when(gpu_available, |el| {
                        el.on_click(cx.listener(move |this, _: &ClickEvent, window, cx| {
                            if this.gpu_in_use() {
                                this.apply_gpu_settings(false, "cpu".to_string(), cur_dev, cur_flash, cur_threads, window, cx);
                            } else {
                                this.apply_gpu_settings(true, "auto".to_string(), cur_dev, cur_flash, cur_threads, window, cx);
                            }
                        }))
                    })),
            )
            .child(self.render_advanced_row(
                GuiTab::Modeles,
                "Moteur de calcul, threads processeur, autres modèles",
                cx,
            ))
            .into_any_element()
    }

    fn choice_label(&self, choices: &[(&str, &str, &str)], current: &str) -> String {
        let (id, title) = choices
            .iter()
            .find(|(id, _, _)| *id == current)
            .map(|(id, title, _)| (*id, *title))
            .unwrap_or((choices[0].0, choices[0].1));
        match self.model_meta(id) {
            Some(meta) => format!("{} · {}", title, format_size(meta.file_size_mb)),
            None => title.to_string(),
        }
    }

    fn choice_items(
        &self,
        key: &'static str,
        choices: &[(&'static str, &'static str, &'static str)],
        current: &str,
        cx: &mut Context<Self>,
    ) -> Vec<MenuItem> {
        choices
            .iter()
            .filter_map(|(id, title, hint)| {
                let meta = self.model_meta(id)?;
                let installed = is_model_installed(meta);
                let id_owned = (*id).to_string();
                Some(MenuItem {
                    id: id_owned.clone(),
                    title: (*title).to_string(),
                    hint: if installed { format!("{hint} · installé") } else { (*hint).to_string() },
                    right: format_size(meta.file_size_mb),
                    selected: *id == current,
                    on_pick: Box::new(cx.listener(move |this, _: &ClickEvent, _, cx| {
                        if key == "whisper" {
                            this.whisper_choice = id_owned.clone();
                        } else {
                            this.hibiki_choice = id_owned.clone();
                        }
                        this.open_menu = None;
                        cx.notify();
                    })),
                })
            })
            .collect()
    }

    /// One model family on one line: status, name, optional variant picker, action
    /// button, and a segmented progress bar while it downloads.
    fn render_model_line(
        &self,
        title: &'static str,
        subtitle: &'static str,
        model_id: &str,
        dropdown: Option<AnyElement>,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let Some(meta) = self.model_meta(model_id).cloned() else {
            return div().into_any_element();
        };
        let active = self.is_model_active(&meta);
        let installed = is_model_installed(&meta);
        let downloading = self.is_downloading && self.download_model_id == meta.id;
        let mono = self.mono(cx);
        let line_id = SharedString::from(format!("model-line-{}", meta.id));

        let action: AnyElement = if downloading {
            div()
                .text_sm()
                .font_bold()
                .font_family(mono.clone())
                .text_color(BLUE)
                .child(format!("{:.0} %", self.download_pct))
                .into_any_element()
        } else if active {
            div()
                .px_3()
                .py_1()
                .bg(BLUE_TINT)
                .border_2()
                .border_color(BLUE)
                .text_xs()
                .font_semibold()
                .text_color(BLUE)
                .child("Actif")
                .into_any_element()
        } else {
            let meta_for_click = meta.clone();
            btn_sm(
                SharedString::from(format!("act-{}", meta.id)),
                if installed { "Utiliser" } else { "Télécharger" },
                Btn::Neutral,
            )
            .on_click(cx.listener(move |this, _: &ClickEvent, window, cx| {
                if meta_for_click.kind == KIND_TRANSLATION {
                    this.set_translation_engine(ENGINE_MADLAD, window, cx);
                } else {
                    this.activate_local_model(meta_for_click.clone(), window, cx);
                }
            }))
            .into_any_element()
        };

        v_flex()
            .id(line_id)
            .w_full()
            .gap_2()
            .px_3()
            .py_2p5()
            .bg(if downloading { WHITE } else { PAPER })
            .border_2()
            .border_color(if downloading { BLUE } else { GREY })
            .child(
                h_flex()
                    .w_full()
                    .items_center()
                    .justify_between()
                    .gap_4()
                    .child(
                        h_flex()
                            .flex_1()
                            .min_w_0()
                            .gap_2p5()
                            .items_center()
                            .child(div().flex_none().size(px(8.)).bg(if active || downloading {
                                BLUE
                            } else if installed {
                                INK
                            } else {
                                GREY_DARK
                            }))
                            .child(div().text_sm().font_semibold().text_color(INK).child(title))
                            .child(div().text_sm().text_color(TEXT_MUTED).child(if downloading {
                                format!("Téléchargement de {}…", meta.name)
                            } else {
                                subtitle.to_string()
                            })),
                    )
                    .child(
                        h_flex()
                            .flex_none()
                            .gap_2()
                            .items_center()
                            .when_some(dropdown, |el, d| el.child(d))
                            .child(action),
                    ),
            )
            .when(downloading, |el| {
                el.child(block_progress(self.download_pct, 40)).child(
                    div()
                        .text_xs()
                        .text_color(TEXT_MUTED)
                        .child(if self.download_msg.is_empty() {
                            "Téléchargement en cours…".to_string()
                        } else {
                            self.download_msg.clone()
                        }),
                )
            })
            .into_any_element()
    }

    fn render_modeles_advanced(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let cur_backend = if !self.use_gpu { "cpu".to_string() } else { self.gpu_backend.to_ascii_lowercase() };
        let (cur_dev, cur_flash) = (self.gpu_device, self.flash_attn);
        let mono = self.mono(cx);

        #[cfg(target_os = "macos")]
        let backend_options: &[(&str, &str, &str)] = &[
            ("auto", "Automatique (recommandé)", "Choisit le meilleur pour votre Mac"),
            ("metal", "Metal", "Puce Apple"),
            ("cpu", "Processeur seul", "Plus lent, sans carte graphique"),
        ];
        #[cfg(not(target_os = "macos"))]
        let backend_options: &[(&str, &str, &str)] = &[
            ("auto", "Automatique (recommandé)", "Choisit le meilleur pour votre PC"),
            ("vulkan", "Vulkan", "Cartes AMD et Intel"),
            ("cuda", "CUDA", "Cartes NVIDIA"),
            ("cpu", "Processeur seul", "Plus lent, sans carte graphique"),
        ];

        let mut thread_opts = vec![2usize, 4, 8, 12, 16];
        for extra in [crate::stt::recommended_cpu_threads(), self.n_threads] {
            if !thread_opts.contains(&extra) {
                thread_opts.push(extra);
            }
        }
        thread_opts.sort_unstable();

        let other_models: Vec<ModelMetadata> = self
            .models_catalog
            .iter()
            .filter(|m| (m.is_local_gpu && m.default_engine == ENGINE_WHISPER) || m.auto_start_server)
            .cloned()
            .collect();

        v_flex()
            .size_full()
            .p_6()
            .gap_5()
            .overflow_y_scrollbar()
            .child(self.render_back_header("Modèles", cx))
            .child(
                card()
                    .child(section_title("Moteur de calcul"))
                    .child(h_flex().items_stretch().gap_3().children(backend_options.iter().map(|(val, title, hint)| {
                        let val_str = (*val).to_string();
                        option_card(SharedString::from(format!("gpu-backend-{}", val)), title, *hint, cur_backend == *val)
                            .on_click(cx.listener(move |this, _: &ClickEvent, window, cx| {
                                let threads = this.n_threads;
                                this.apply_gpu_settings(val_str != "cpu", val_str.clone(), cur_dev, cur_flash, threads, window, cx);
                            }))
                    })))
                    .child(
                        h_flex()
                            .gap_2()
                            .items_center()
                            .child(div().text_xs().font_medium().text_color(TEXT_MUTED).child("Threads processeur :"))
                            .children(thread_opts.into_iter().map(|th| {
                                let sel = self.n_threads == th;
                                div()
                                    .id(SharedString::from(format!("cpu-threads-{}", th)))
                                    .cursor_pointer()
                                    .px_2p5()
                                    .py_1()
                                    .border_2()
                                    .border_color(if sel { BLUE } else { GREY })
                                    .bg(if sel { BLUE_TINT } else { WHITE })
                                    .text_xs()
                                    .font_bold()
                                    .text_color(if sel { BLUE } else { INK })
                                    .on_click(cx.listener(move |this, _: &ClickEvent, window, cx| {
                                        let (use_gpu, backend) = (this.use_gpu, this.gpu_backend.clone());
                                        this.apply_gpu_settings(use_gpu, backend, cur_dev, cur_flash, th, window, cx);
                                    }))
                                    .child(format!("{}", th))
                            })),
                    ),
            )
            .child(
                card()
                    .gap_2()
                    .child(section_title("Autres modèles"))
                    .children(other_models.into_iter().map(|meta| {
                        let active = self.is_model_active(&meta);
                        let installed = is_model_installed(&meta);
                        let downloading = self.is_downloading && self.download_model_id == meta.id;
                        let is_server = !meta.is_local_gpu;
                        let meta_click = meta.clone();
                        h_flex()
                            .w_full()
                            .items_center()
                            .justify_between()
                            .gap_4()
                            .px_3()
                            .py_2()
                            .bg(PAPER)
                            .border_1()
                            .border_color(GREY)
                            .child(
                                h_flex()
                                    .flex_1()
                                    .min_w_0()
                                    .gap_2p5()
                                    .items_center()
                                    .child(div().flex_none().size(px(8.)).bg(if active {
                                        BLUE
                                    } else if installed || is_server {
                                        INK
                                    } else {
                                        GREY_DARK
                                    }))
                                    .child(div().text_sm().font_medium().text_color(INK).child(meta.name.clone()))
                                    .child(div().text_xs().text_color(TEXT_MUTED).child(if is_server {
                                        "Serveur local, démarré automatiquement".to_string()
                                    } else {
                                        String::new()
                                    })),
                            )
                            .child(
                                h_flex()
                                    .flex_none()
                                    .gap_3()
                                    .items_center()
                                    .child(
                                        div()
                                            .text_xs()
                                            .font_family(mono.clone())
                                            .text_color(TEXT_MUTED)
                                            .child(format_size(meta.file_size_mb)),
                                    )
                                    .child(if active {
                                        div()
                                            .px_3()
                                            .py_1()
                                            .bg(BLUE_TINT)
                                            .border_2()
                                            .border_color(BLUE)
                                            .text_xs()
                                            .font_semibold()
                                            .text_color(BLUE)
                                            .child("Actif")
                                            .into_any_element()
                                    } else if downloading {
                                        div()
                                            .text_xs()
                                            .font_bold()
                                            .text_color(BLUE)
                                            .child(format!("{:.0} %", self.download_pct))
                                            .into_any_element()
                                    } else {
                                        btn_sm(
                                            SharedString::from(format!("adv-act-{}", meta.id)),
                                            if installed || is_server { "Utiliser" } else { "Télécharger" },
                                            Btn::Neutral,
                                        )
                                        .on_click(cx.listener(move |this, _: &ClickEvent, window, cx| {
                                            if meta_click.is_local_gpu {
                                                this.activate_local_model(meta_click.clone(), window, cx);
                                            } else {
                                                this.switch_to_server_model(meta_click.clone(), window, cx);
                                            }
                                        }))
                                        .into_any_element()
                                    }),
                            )
                    })),
            )
    }

    // ═══════════════════════════════════════════════════════════════
    // TAB: LANGUES
    // ═══════════════════════════════════════════════════════════════
    fn render_langues_tab(&self, cx: &mut Context<Self>) -> impl IntoElement {
        if self.advanced_tab == Some(GuiTab::Langues) {
            return v_flex()
                .size_full()
                .p_6()
                .gap_5()
                .overflow_y_scrollbar()
                .child(self.render_back_header("Langues", cx))
                .child(self.render_translation_engine_card(cx))
                .into_any_element();
        }

        let cur_source = self.configured_source_lang.to_lowercase();
        let cur_target = self.configured_target_lang.to_lowercase();
        let source_langs = source_languages();
        let source_label = source_langs
            .iter()
            .find(|(c, _)| *c == cur_source)
            .map(|(_, n)| n.to_string())
            .unwrap_or_else(|| cur_source.to_uppercase());
        let target_label = support::OFFERED_LANGUAGES
            .iter()
            .find(|(c, _)| *c == cur_target)
            .map(|(_, n)| n.to_string())
            .unwrap_or_else(|| cur_target.to_uppercase());

        let engine = self.active_engine.clone();
        let source_items: Vec<MenuItem> = source_langs
            .iter()
            .map(|(code, name)| {
                let code_s = code.to_string();
                let tgt = cur_target.clone();
                MenuItem {
                    id: code_s.clone(),
                    title: name.to_string(),
                    hint: if support::understands(&engine, code) {
                        String::new()
                    } else {
                        format!("Non compris en mode {}", self.mode_label())
                    },
                    right: if *code == "auto" { "AUTO".into() } else { code.to_uppercase() },
                    selected: cur_source == *code,
                    on_pick: Box::new(cx.listener(move |this, _: &ClickEvent, _, cx| {
                        this.open_menu = None;
                        this.set_languages(code_s.clone(), tgt.clone(), cx);
                    })),
                }
            })
            .collect();
        let target_items: Vec<MenuItem> = support::OFFERED_LANGUAGES
            .iter()
            .map(|(code, name)| {
                let code_s = code.to_string();
                let src = cur_source.clone();
                MenuItem {
                    id: code_s.clone(),
                    title: name.to_string(),
                    hint: String::new(),
                    right: code.to_uppercase(),
                    selected: cur_target == *code,
                    on_pick: Box::new(cx.listener(move |this, _: &ClickEvent, _, cx| {
                        this.open_menu = None;
                        this.set_languages(src.clone(), code_s.clone(), cx);
                    })),
                }
            })
            .collect();

        let translate_on = self.translation_engine != ENGINE_OFF;
        let (swap_src, swap_tgt) = (cur_source.clone(), cur_target.clone());

        v_flex()
            .size_full()
            .p_6()
            .gap_5()
            .overflow_y_scrollbar()
            .child(
                card()
                    .child(title_with_info(
                        "Langues",
                        "info-langs",
                        "Choisissez la langue que vous parlez et celle dans laquelle le texte est traduit. « Détection automatique » reconnaît la langue toute seule.",
                    ))
                    .child(
                        h_flex()
                            .w_full()
                            .gap_4()
                            .items_end()
                            .child(
                                v_flex()
                                    .flex_1()
                                    .gap_1p5()
                                    .child(div().text_xs().text_color(TEXT_MUTED).child("Je parle"))
                                    .child(self.render_dropdown("src-lang", source_label, source_items, cx)),
                            )
                            .child(
                                btn("btn-swap-langs", "⇄", Btn::Ghost)
                                    .px_3()
                                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                        if swap_src != "auto" {
                                            this.set_languages(swap_tgt.clone(), swap_src.clone(), cx);
                                        }
                                    })),
                            )
                            .child(
                                v_flex()
                                    .flex_1()
                                    .gap_1p5()
                                    .child(div().text_xs().text_color(TEXT_MUTED).child("Traduire en"))
                                    .child(self.render_dropdown("tgt-lang", target_label, target_items, cx)),
                            ),
                    ),
            )
            .child(
                card()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .child(
                        v_flex()
                            .gap_0p5()
                            .child(title_with_info(
                                "Traduire automatiquement",
                                "info-translate",
                                "Affiche la traduction sous le texte reconnu. La traduction se fait sur votre ordinateur.",
                            ))
                            .child(div().text_xs().text_color(TEXT_MUTED).child("Sur votre ordinateur, rien n'est envoyé sur Internet.")),
                    )
                    .child(toggle("toggle-translate", translate_on).on_click(cx.listener(
                        move |this, _: &ClickEvent, window, cx| {
                            if this.translation_engine == ENGINE_OFF {
                                this.set_translation_engine(ENGINE_MADLAD, window, cx);
                            } else {
                                this.set_translation_engine(ENGINE_OFF, window, cx);
                            }
                        },
                    ))),
            )
            .child(self.render_language_limits())
            .child(self.render_advanced_row(GuiTab::Langues, "Moteur de traduction", cx))
            .into_any_element()
    }

    fn render_translation_engine_card(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let madlad_installed = crate::stt::models::is_model_id_installed(crate::stt::models::MADLAD_MODEL_ID);
        let options: Vec<(&'static str, &'static str, String)> = vec![
            (
                ENGINE_MADLAD,
                "MADLAD (recommandé)",
                if madlad_installed {
                    "Intégré, 400 langues, hors ligne".to_string()
                } else {
                    "À télécharger (1,6 Go)".to_string()
                },
            ),
            (ENGINE_LOCAL_LLM, "LLM local", format!("LM Studio ou Ollama · {}", self.translation_llm_url)),
            (ENGINE_OFF, "Désactivé", "Transcription seule".to_string()),
        ];
        card()
            .child(section_title("Moteur de traduction"))
            .child(h_flex().items_stretch().gap_3().children(options.into_iter().map(|(id, title, hint)| {
                option_card(SharedString::from(format!("trans-engine-{}", id)), title, hint, self.translation_engine == id)
                    .on_click(cx.listener(move |this, _: &ClickEvent, window, cx| {
                        this.set_translation_engine(id, window, cx);
                    }))
            })))
    }

    // ═══════════════════════════════════════════════════════════════
    // TAB: AUDIO
    // ═══════════════════════════════════════════════════════════════
    fn set_vad_threshold(&mut self, val: f32, cx: &mut Context<Self>) {
        self.vad_threshold = val;
        let mut cfg = self.state.config.blocking_write();
        cfg.audio.vad_threshold = val;
        let _ = cfg.save_default();
        cx.notify();
    }

    fn set_vad_silence(&mut self, val: u64, cx: &mut Context<Self>) {
        self.vad_silence_ms = val;
        let mut cfg = self.state.config.blocking_write();
        cfg.audio.vad_silence_duration_ms = val;
        let _ = cfg.save_default();
        cx.notify();
    }

    fn render_audio_tab(&self, cx: &mut Context<Self>) -> impl IntoElement {
        if self.advanced_tab == Some(GuiTab::AudioVad) {
            return self.render_audio_advanced(cx).into_any_element();
        }

        let sensitivity: Vec<(String, &'static str, bool, ClickFn)> = [(0.025f32, "Faible"), (0.015, "Normale"), (0.008, "Élevée")]
            .into_iter()
            .map(|(val, label)| {
                (
                    format!("vad-sens-{label}"),
                    label,
                    (self.vad_threshold - val).abs() < 0.002,
                    Box::new(cx.listener(move |this, _: &ClickEvent, _, cx| this.set_vad_threshold(val, cx))) as ClickFn,
                )
            })
            .collect();
        let sentence_end: Vec<(String, &'static str, bool, ClickFn)> = [(400u64, "Courte"), (700, "Naturelle"), (1000, "Longue")]
            .into_iter()
            .map(|(val, label)| {
                (
                    format!("vad-end-{label}"),
                    label,
                    self.vad_silence_ms == val,
                    Box::new(cx.listener(move |this, _: &ClickEvent, _, cx| this.set_vad_silence(val, cx))) as ClickFn,
                )
            })
            .collect();

        v_flex()
            .size_full()
            .p_6()
            .gap_5()
            .overflow_y_scrollbar()
            .child(self.render_sources_card(cx))
            .child(
                card()
                    .child(section_title("Détection de la voix"))
                    .child(
                        h_flex()
                            .w_full()
                            .gap_6()
                            .child(
                                v_flex()
                                    .flex_1()
                                    .gap_2()
                                    .child(title_with_info_sm(
                                        "Sensibilité",
                                        "info-sens",
                                        "Montez si votre voix n'est pas toujours captée. Baissez si des bruits (clavier, ventilation) déclenchent du texte.",
                                    ))
                                    .child(segmented(sensitivity)),
                            )
                            .child(
                                v_flex()
                                    .flex_1()
                                    .gap_2()
                                    .child(title_with_info_sm(
                                        "Fin de phrase",
                                        "info-end",
                                        "Temps de silence avant d'afficher la phrase. Courte : plus réactif. Longue : garde les phrases entières.",
                                    ))
                                    .child(segmented(sentence_end)),
                            ),
                    ),
            )
            .child(self.render_advanced_row(
                GuiTab::AudioVad,
                "Seuil exact, durées minimale et maximale d'une phrase",
                cx,
            ))
            .into_any_element()
    }

    fn render_audio_advanced(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let mono = self.mono(cx);
        let threshold_opts = [
            (0.008f32, "0,8 %", "Voix faible"),
            (0.015, "1,5 %", "Recommandé"),
            (0.025, "2,5 %", "Pièce bruyante"),
            (0.040, "4 %", "Très bruyant"),
        ];
        let silence_opts = [
            (400u64, "400 ms", "Rapide"),
            (700, "700 ms", "Recommandé"),
            (1000, "1 s", "Pauses courtes"),
            (1500, "1,5 s", "Longues phrases"),
        ];
        let min_opts = [(200u64, "200 ms"), (350, "350 ms (recommandé)"), (500, "500 ms")];
        let max_opts = [(8000u64, "8 s"), (15000, "15 s (recommandé)"), (25000, "25 s")];

        let value_chip = |text: String| {
            div()
                .px_2()
                .py_0p5()
                .bg(BLUE_TINT)
                .border_1()
                .border_color(BLUE)
                .text_xs()
                .font_bold()
                .font_family(mono.clone())
                .text_color(BLUE)
                .child(text)
        };

        v_flex()
            .size_full()
            .p_6()
            .gap_5()
            .overflow_y_scrollbar()
            .child(self.render_back_header("Audio", cx))
            .child(
                card()
                    .child(
                        h_flex()
                            .justify_between()
                            .items_center()
                            .child(
                                v_flex()
                                    .child(section_title("Seuil de détection"))
                                    .child(div().text_xs().text_color(TEXT_MUTED).child("Volume minimal pour capter la voix")),
                            )
                            .child(value_chip(format!("{:.1} %", self.vad_threshold * 100.0))),
                    )
                    .child(h_flex().items_stretch().gap_3().children(threshold_opts.into_iter().map(|(val, title, hint)| {
                        option_card(
                            SharedString::from(format!("vad-th-{:.3}", val)),
                            title,
                            hint,
                            (self.vad_threshold - val).abs() < 0.002,
                        )
                        .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| this.set_vad_threshold(val, cx)))
                    }))),
            )
            .child(
                card()
                    .child(
                        h_flex()
                            .justify_between()
                            .items_center()
                            .child(
                                v_flex()
                                    .child(section_title("Silence de fin de phrase"))
                                    .child(div().text_xs().text_color(TEXT_MUTED).child("Pause avant d'afficher la phrase")),
                            )
                            .child(value_chip(format!("{} ms", self.vad_silence_ms))),
                    )
                    .child(h_flex().items_stretch().gap_3().children(silence_opts.into_iter().map(|(val, title, hint)| {
                        option_card(SharedString::from(format!("vad-sil-{}", val)), title, hint, self.vad_silence_ms == val)
                            .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| this.set_vad_silence(val, cx)))
                    }))),
            )
            .child(
                h_flex()
                    .gap_5()
                    .child(
                        card()
                            .flex_1()
                            .child(section_title("Durée minimale"))
                            .child(div().text_xs().text_color(TEXT_MUTED).child("Ignore toux et clics."))
                            .child(h_flex().gap_2().children(min_opts.into_iter().map(|(val, label)| {
                                option_card(SharedString::from(format!("vad-min-{}", val)), label, "", self.vad_min_speech_ms == val)
                                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                        this.vad_min_speech_ms = val;
                                        let mut cfg = this.state.config.blocking_write();
                                        cfg.audio.vad_min_speech_ms = val;
                                        let _ = cfg.save_default();
                                        cx.notify();
                                    }))
                            }))),
                    )
                    .child(
                        card()
                            .flex_1()
                            .child(section_title("Durée maximale"))
                            .child(div().text_xs().text_color(TEXT_MUTED).child("Coupe si on parle sans pause."))
                            .child(h_flex().gap_2().children(max_opts.into_iter().map(|(val, label)| {
                                option_card(SharedString::from(format!("vad-max-{}", val)), label, "", self.vad_max_speech_ms == val)
                                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                        this.vad_max_speech_ms = val;
                                        let mut cfg = this.state.config.blocking_write();
                                        cfg.audio.vad_max_speech_ms = val;
                                        let _ = cfg.save_default();
                                        cx.notify();
                                    }))
                            }))),
                    ),
            )
    }

    // ═══════════════════════════════════════════════════════════════
    // TAB: INCRUSTATION (OBS STUDIO OVERLAY)
    // ═══════════════════════════════════════════════════════════════
    fn render_incrustation_tab(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let port = self.state.http_port;
        let obs_url = format!("http://127.0.0.1:{}/obs", port);
        let mono = self.mono(cx);
        let obs = self.obs_cfg.clone();

        let mode_items = self.obs_choices(
            "obs-mode",
            &[("dual", "Les deux"), ("translated", "Traduction"), ("source", "Original")],
            obs.mode.as_str(),
            |o, v| o.mode = v.to_string(),
            cx,
        );
        let pos_items = self.obs_choices(
            "obs-pos",
            &[("top", "Haut"), ("center", "Centre"), ("bottom", "Bas")],
            obs.position.as_str(),
            |o, v| o.position = v.to_string(),
            cx,
        );
        const SIZES: &[(&str, &str)] = &[("28", "Petit"), ("36", "Moyen"), ("48", "Grand"), ("64", "Très grand")];
        const FADES: &[(&str, &str)] = &[("0", "Jamais"), ("3", "3 s"), ("6", "6 s"), ("12", "12 s")];
        let size_items = self.obs_choices(
            "obs-size",
            SIZES,
            nearest_choice(SIZES, obs.font_size),
            |o, v| o.font_size = v.parse().unwrap_or(36),
            cx,
        );
        let fade_items = self.obs_choices(
            "obs-fade",
            FADES,
            nearest_choice(FADES, obs.fade_timeout_secs),
            |o, v| o.fade_timeout_secs = v.parse().unwrap_or(0),
            cx,
        );
        let themes: [(&'static str, &'static str, &'static str); 3] = [
            ("band", "Bandeau", "Fond sombre, lisible partout"),
            ("outline", "Contour", "Texte seul, bord noir"),
            ("paper", "Papier", "Carte blanche, ombre franche"),
        ];

        v_flex()
            .size_full()
            .p_6()
            .gap_5()
            .overflow_y_scrollbar()
            .child(
                h_flex()
                    .w_full()
                    .gap_5()
                    .items_start()
                    .child(
                        card()
                            .w_auto()
                            .flex_none()
                            .gap_3()
                            .child(title_with_info(
                                "Aperçu",
                                "info-preview",
                                "Rendu des sous-titres dans une scène OBS en 1920 × 1080. Les réglages s'appliquent à OBS en 2 secondes, sans recharger la source.",
                            ))
                            .child(self.render_obs_preview(&obs))
                            .child(div().text_xs().text_color(TEXT_MUTED).child(if obs.fade_timeout_secs == 0 {
                                "Le sous-titre reste affiché.".to_string()
                            } else {
                                format!("Le sous-titre disparaît {} s après la dernière phrase.", obs.fade_timeout_secs)
                            })),
                    )
                    .child(
                        card()
                            .flex_1()
                            .gap_3()
                            .child(section_title("Ajouter dans OBS"))
                            .child(div().text_sm().text_color(INK).child("1. Ajoutez une source « Navigateur »."))
                            .child(div().text_sm().text_color(INK).child("2. Collez le lien :"))
                            .child(div().text_sm().font_family(mono).text_color(BLUE).child(obs_url))
                            .child(div().text_sm().text_color(INK).child("3. Taille 1920 × 1080. Le fond est transparent."))
                            .child(
                                v_flex()
                                    .gap_2()
                                    .pt_2()
                                    .child(
                                        btn("btn-copy-obs-incrust", "Copier le lien", Btn::Primary)
                                            .child(Icon::new(IconName::Copy).small().text_color(WHITE))
                                            .flex_row_reverse()
                                            .on_click(cx.listener(Self::copy_obs_url)),
                                    )
                                    .child(
                                        btn("btn-send-test-sub", "Envoyer un test", Btn::Neutral)
                                            .child(Icon::new(IconName::Play).small().text_color(INK))
                                            .flex_row_reverse()
                                            .on_click(cx.listener(Self::send_test_subtitle)),
                                    ),
                            ),
                    ),
            )
            .child(
                card()
                    .gap_4()
                    .child(section_title("Personnaliser"))
                    .child(obs_row("Texte affiché", segmented(mode_items)))
                    .child(obs_row("Position", segmented(pos_items)))
                    .child(obs_row("Taille du texte", segmented(size_items)))
                    .child(obs_row(
                        "Style",
                        h_flex().w_full().items_stretch().gap_3().children(themes.into_iter().map(|(val, title, hint)| {
                            option_card(SharedString::from(format!("obs-theme-{val}")), title, hint, obs.theme == val).on_click(
                                cx.listener(move |this, _: &ClickEvent, _, cx| this.set_obs(|o| o.theme = val.to_string(), cx)),
                            )
                        })),
                    ))
                    .child(obs_row("Couleur du texte", self.obs_swatches("obs-text", TEXT_SWATCHES, &obs.text_color, false, cx)))
                    .child(obs_row("Couleur des noms", self.obs_swatches("obs-accent", ACCENT_SWATCHES, &obs.highlight_color, true, cx)))
                    .child(obs_row("Disparition", segmented(fade_items)))
                    .child(obs_row(
                        "Nom de la personne",
                        h_flex()
                            .gap_3()
                            .items_center()
                            .child(toggle("toggle-obs-speaker", obs.show_speaker).on_click(cx.listener(
                                |this, _: &ClickEvent, _, cx| this.set_obs(|o| o.show_speaker = !o.show_speaker, cx),
                            )))
                            .child(div().text_xs().text_color(TEXT_MUTED).child("Affiché quand plusieurs sources audio ont un nom.")),
                    )),
            )
    }

    fn set_obs(&mut self, f: impl FnOnce(&mut ObsConfig), cx: &mut Context<Self>) {
        self.state.update_obs_blocking(f);
        self.obs_cfg = self.state.config.blocking_read().obs.clone();
        cx.notify();
    }

    /// Segmented choices bound to one OBS setting.
    fn obs_choices(
        &self,
        key: &'static str,
        options: &[(&'static str, &'static str)],
        current: &str,
        apply: fn(&mut ObsConfig, &str),
        cx: &mut Context<Self>,
    ) -> Vec<(String, &'static str, bool, ClickFn)> {
        options
            .iter()
            .map(|&(val, label)| {
                (
                    format!("{key}-{val}"),
                    label,
                    current == val,
                    Box::new(cx.listener(move |this, _: &ClickEvent, _, cx| this.set_obs(|o| apply(o, val), cx))) as ClickFn,
                )
            })
            .collect()
    }

    fn obs_swatches(
        &self,
        key: &'static str,
        colors: &'static [(&'static str, &'static str)],
        current: &str,
        accent: bool,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        h_flex().gap_2().items_center().children(colors.iter().map(|&(hex, name)| {
            let selected = current.eq_ignore_ascii_case(hex);
            div()
                .id(SharedString::from(format!("{key}-{hex}")))
                .p(px(2.))
                .border_2()
                .border_color(if selected { BLUE } else { TRANSPARENT })
                .cursor_pointer()
                .tooltip(move |window, cx| Tooltip::new(name).build(window, cx))
                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                    this.set_obs(
                        |o| {
                            if accent {
                                o.highlight_color = hex.to_string();
                            } else {
                                o.text_color = hex.to_string();
                            }
                        },
                        cx,
                    )
                }))
                .child(div().size(px(26.)).bg(hex_rgba(hex)).border_2().border_color(INK))
        }))
    }

    /// 1920 × 1080 scene scaled down, with the subtitle drawn as OBS will show it.
    fn render_obs_preview(&self, obs: &ObsConfig) -> impl IntoElement {
        let scale = PREVIEW_W / 1920.0;
        let fs = (obs.font_size as f32 * scale).max(6.0);
        let placeholder = self.latest_source_text.is_empty() || self.latest_source_text.starts_with("En attente");
        let original = if placeholder {
            "Bonjour à tous, bienvenue dans le direct !".to_string()
        } else {
            self.latest_source_text.clone()
        };
        let translated = if placeholder || self.latest_trans_text.is_empty() {
            "Hello everyone, welcome to the stream!".to_string()
        } else {
            self.latest_trans_text.clone()
        };
        let (main_line, small_line) = match obs.mode.as_str() {
            "source" => (original, None),
            "translated" => (translated, None),
            _ => (translated, Some(original)),
        };
        let speaker = self
            .audio_cfg
            .speaker_label(MAIN_SOURCE_ID)
            .unwrap_or_else(|| "Interlocuteur 1".to_string());
        let theme = obs.theme.clone();
        let mut text_color = hex_rgba(&obs.text_color);
        if theme == "paper" && obs.text_color.eq_ignore_ascii_case("#ffffff") {
            text_color = INK;
        }
        let accent = hex_rgba(&obs.highlight_color);

        let subtitle = v_flex()
            .items_center()
            .max_w(relative(0.9))
            .px(px(fs * 0.9))
            .py(px(fs * 0.45))
            .map(|el| match theme.as_str() {
                "outline" => el,
                "paper" => el.bg(WHITE).border_1().border_color(INK).shadow(hard_shadow(2.)),
                _ => el.bg(Rgba { r: 0.04, g: 0.04, b: 0.04, a: 0.78 }),
            })
            .when(obs.show_speaker, |el| {
                el.child(
                    div()
                        .mb(px(fs * 0.35))
                        .px(px(fs * 0.3))
                        .py(px(fs * 0.06))
                        .bg(accent)
                        .text_size(px(fs * 0.5))
                        .font_bold()
                        .text_color(WHITE)
                        .child(speaker.to_uppercase()),
                )
            })
            .when_some(small_line, |el, line| {
                el.child(
                    div()
                        .text_center()
                        .text_size(px(fs * 0.62))
                        .font_semibold()
                        .text_color(Rgba { a: 0.78, ..text_color })
                        .child(line),
                )
            })
            .child(div().text_center().text_size(px(fs)).font_bold().text_color(text_color).child(main_line));

        div()
            .relative()
            .flex_none()
            .w(px(PREVIEW_W))
            .h(px(PREVIEW_W * 9.0 / 16.0))
            .overflow_hidden()
            .bg(rgba_hex(0x3a4150))
            .border_2()
            .border_color(INK)
            // A pretend scene: a game window and a webcam.
            .child(div().absolute().left(px(28.)).top(px(24.)).w(px(410.)).h(px(230.)).bg(rgba_hex(0x5b6b8c)))
            .child(div().absolute().right(px(24.)).top(px(24.)).w(px(150.)).h(px(100.)).bg(rgba_hex(0x8a6f5c)))
            .child(
                div()
                    .absolute()
                    .top_0()
                    .left_0()
                    .size_full()
                    .flex()
                    .flex_col()
                    .items_center()
                    .px(px(PREVIEW_W * 0.05))
                    .map(|el| match obs.position.as_str() {
                        "top" => el.justify_start().pt(px(PREVIEW_W * 9.0 / 16.0 * 0.06)),
                        "center" => el.justify_center(),
                        _ => el.justify_end().pb(px(PREVIEW_W * 9.0 / 16.0 * 0.06)),
                    })
                    .child(subtitle),
            )
    }

    // ═══════════════════════════════════════════════════════════════
    // AUDIO SOURCES
    // ═══════════════════════════════════════════════════════════════

    /// One text field per source for the speaker name. Created here because a text
    /// field needs the window.
    fn ensure_name_inputs(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let mut wanted: Vec<(String, String)> = vec![(MAIN_SOURCE_ID.to_string(), self.audio_cfg.speaker_label.clone())];
        wanted.extend(self.audio_cfg.extra_sources.iter().map(|s| (s.id.clone(), s.label.clone())));
        self.name_inputs.retain(|id, _| wanted.iter().any(|(w, _)| w == id));
        for (id, label) in wanted {
            if self.name_inputs.contains_key(&id) {
                continue;
            }
            let placeholder = if id == MAIN_SOURCE_ID { "Votre nom (facultatif)" } else { "Nom de la personne" };
            let input = cx.new(|cx| InputState::new(window, cx).placeholder(placeholder).default_value(label));
            let source_id = id.clone();
            let sub = cx.subscribe_in(&input, window, move |this: &mut Self, input, ev: &InputEvent, _window, cx| {
                if matches!(ev, InputEvent::Change) {
                    let value = input.read(cx).value().to_string();
                    let sid = source_id.clone();
                    this.state.update_audio_blocking(|audio| set_source_label(audio, &sid, value));
                    this.audio_cfg = this.state.config.blocking_read().audio.clone();
                    cx.notify();
                }
            });
            self._subscriptions.push(sub);
            self.name_inputs.insert(id, input);
        }
    }

    fn update_audio(&mut self, f: impl FnOnce(&mut AudioConfig), cx: &mut Context<Self>) {
        self.state.update_audio_blocking(f);
        self.audio_cfg = self.state.config.blocking_read().audio.clone();
        self.open_menu = None;
        cx.notify();
    }

    fn render_sources_card(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let main_status = self.source_status.get(MAIN_SOURCE_ID).cloned().unwrap_or_default();
        let used = used_devices(&self.audio_cfg);

        // Main microphone picker.
        let mut device_items = vec![MenuItem {
            id: "__default".into(),
            title: "Micro par défaut du système".into(),
            hint: String::new(),
            right: String::new(),
            selected: self.audio_cfg.device_name.is_none(),
            on_pick: Box::new(cx.listener(|this, _: &ClickEvent, _, cx| this.update_audio(|a| a.device_name = None, cx))),
        }];
        for dev in self.available_devices.iter() {
            let taken = used.iter().any(|(d, lb)| d == dev && !lb) && self.audio_cfg.device_name.as_deref() != Some(dev);
            if taken {
                continue;
            }
            let name = dev.clone();
            device_items.push(MenuItem {
                id: dev.clone(),
                title: dev.clone(),
                hint: String::new(),
                right: String::new(),
                selected: self.audio_cfg.device_name.as_deref() == Some(dev),
                on_pick: Box::new(cx.listener(move |this, _: &ClickEvent, _, cx| {
                    let n = name.clone();
                    this.update_audio(|a| a.device_name = Some(n), cx)
                })),
            });
        }
        let device_label = match &self.audio_cfg.device_name {
            Some(d) => d.clone(),
            None if !main_status.device.is_empty() => format!("Par défaut · {}", main_status.device),
            None => "Micro par défaut".to_string(),
        };
        let main_picker = self.render_dropdown("device", device_label, device_items, cx).into_any_element();

        // Sources that can be added.
        let mut add_items: Vec<MenuItem> = Vec::new();
        for dev in self.available_devices.iter().filter(|d| !used.iter().any(|(u, lb)| u == *d && !lb)) {
            let name = dev.clone();
            add_items.push(MenuItem {
                id: format!("in-{dev}"),
                title: dev.clone(),
                hint: "Micro ou câble virtuel".into(),
                right: String::new(),
                selected: false,
                on_pick: Box::new(cx.listener(move |this, _: &ClickEvent, _, cx| this.add_audio_source(name.clone(), false, cx))),
            });
        }
        for dev in self.loopback_devices.iter().filter(|d| !used.iter().any(|(u, lb)| u == *d && *lb)) {
            let name = dev.clone();
            add_items.push(MenuItem {
                id: format!("out-{dev}"),
                title: dev.clone(),
                hint: "Son joué par l'ordinateur (appel, jeu, vidéo)".into(),
                right: String::new(),
                selected: false,
                on_pick: Box::new(cx.listener(move |this, _: &ClickEvent, _, cx| this.add_audio_source(name.clone(), true, cx))),
            });
        }
        let add_open = self.open_menu == Some("add-source");
        let streaming = self.active_engine == ENGINE_KYUTAI || self.active_engine == ENGINE_HIBIKI;
        let has_extras = self.audio_cfg.extra_sources.iter().any(|s| s.enabled);
        let tip = if AudioDeviceManager::loopback_supported() {
            "Ajoutez un micro par personne pour afficher qui parle. Vous pouvez aussi ajouter un câble virtuel (VB-Cable, VoiceMeeter) ou le son de l'ordinateur, par exemple un appel Discord."
        } else {
            "Ajoutez un micro par personne pour afficher qui parle. Pour le son d'une application (appel, jeu), installez un câble virtuel comme BlackHole (macOS) ou utilisez un « Monitor » PulseAudio / PipeWire (Linux) : il apparaît ici comme un micro."
        };

        let extras: Vec<AnyElement> = self
            .audio_cfg
            .extra_sources
            .iter()
            .map(|src| {
                let status = self.source_status.get(&src.id).cloned().unwrap_or_default();
                let id_toggle = src.id.clone();
                let id_remove = src.id.clone();
                let kind = if src.loopback { "Son de l'ordinateur" } else { "Micro" };
                let controls = h_flex()
                    .gap_2()
                    .items_center()
                    .child(
                        toggle_sm(SharedString::from(format!("src-on-{}", src.id)), src.enabled).on_click(cx.listener(
                            move |this, _: &ClickEvent, _, cx| {
                                let id = id_toggle.clone();
                                this.update_audio(
                                    |a| {
                                        if let Some(s) = a.extra_sources.iter_mut().find(|s| s.id == id) {
                                            s.enabled = !s.enabled;
                                        }
                                    },
                                    cx,
                                )
                            },
                        )),
                    )
                    .child(
                        btn_sm(SharedString::from(format!("src-del-{}", src.id)), "Retirer", Btn::Neutral).on_click(cx.listener(
                            move |this, _: &ClickEvent, _, cx| {
                                let id = id_remove.clone();
                                this.update_audio(|a| a.extra_sources.retain(|s| s.id != id), cx)
                            },
                        )),
                    )
                    .into_any_element();
                let device = div().text_sm().text_color(TEXT_MUTED).truncate().child(src.device_name.clone()).into_any_element();
                self.render_source_row(&src.id, kind, device, &status, src.enabled, Some(controls))
            })
            .collect();

        card()
            .gap_3()
            .child(title_with_info("Sources audio", "info-sources", tip))
            .child(self.render_source_row(MAIN_SOURCE_ID, "Micro principal", main_picker, &main_status, true, None))
            .children(extras)
            .child(
                v_flex()
                    .child(
                        btn("btn-add-source", "+ Ajouter une source", Btn::Ghost).on_click(cx.listener(
                            |this, _: &ClickEvent, _, cx| {
                                this.refresh_devices();
                                this.open_menu = Some("add-source");
                                cx.notify();
                            },
                        )),
                    )
                    .when(add_open, |el| el.child(self.render_menu_panel("add-source", add_items, 340., cx))),
            )
            .when(streaming && has_extras, |el| {
                el.child(
                    div()
                        .px_3()
                        .py_2()
                        .bg(PAPER)
                        .border_1()
                        .border_color(GREY_DARK)
                        .text_xs()
                        .text_color(INK)
                        .child("En mode Temps réel ou Traduction simultanée, seul le micro principal est écouté. Choisissez Haute précision pour écouter toutes les sources."),
                )
            })
    }

    fn render_source_row(
        &self,
        id: &str,
        kind: &'static str,
        device: AnyElement,
        status: &SourceStatus,
        enabled: bool,
        controls: Option<AnyElement>,
    ) -> AnyElement {
        let ok = status.error.is_none();
        let pct = level_pct(status.level);
        let name_input = self.name_inputs.get(id).cloned();
        v_flex()
            .w_full()
            .gap_1p5()
            .px_3()
            .py_2p5()
            .bg(PAPER)
            .border_2()
            .border_color(if ok { GREY } else { RED })
            .child(
                h_flex()
                    .w_full()
                    .gap_3()
                    .items_center()
                    .child(div().flex_none().size(px(8.)).bg(if !enabled {
                        GREY_DARK
                    } else if !ok {
                        RED
                    } else if pct > 8.0 {
                        BLUE
                    } else {
                        INK
                    }))
                    .child(
                        v_flex()
                            .w(px(250.))
                            .flex_none()
                            .gap_1()
                            .child(div().text_xs().font_semibold().text_color(TEXT_MUTED).child(kind))
                            .child(device),
                    )
                    .child(
                        div()
                            .w(px(190.))
                            .flex_none()
                            .bg(WHITE)
                            .border_2()
                            .border_color(INK)
                            .when_some(name_input, |el, input| el.child(Input::new(&input).appearance(false).small())),
                    )
                    .child(div().flex_1().min_w(px(80.)).child(block_progress(if enabled { pct } else { 0.0 }, 14)))
                    .when_some(controls, |el, c| el.child(c)),
            )
            .when_some(status.error.clone(), |el, err| {
                el.child(div().text_xs().text_color(RED).child(format!("Indisponible : {err}")))
            })
            .into_any_element()
    }

    fn add_audio_source(&mut self, device: String, loopback: bool, cx: &mut Context<Self>) {
        let id = format!("src-{}", chrono::Local::now().timestamp_millis());
        self.update_audio(
            |a| {
                a.extra_sources.push(AudioSourceConfig { id, device_name: device, loopback, label: String::new(), enabled: true })
            },
            cx,
        );
    }

    /// What the current mode can do with the chosen languages.
    fn render_language_limits(&self) -> impl IntoElement {
        let warnings = support::warnings(
            &self.active_engine,
            &self.configured_source_lang,
            &self.configured_target_lang,
            &self.translation_engine,
        );
        card()
            .gap_2()
            .child(title_with_info(
                "Mode actuel",
                "info-limits",
                "Temps réel : français et anglais. Haute précision : 99 langues. Traduction simultanée : français vers anglais. La traduction de texte (MADLAD) couvre toutes les langues de la liste.",
            ))
            .child(div().text_sm().text_color(INK).child(support::mode_summary(&self.active_engine)))
            .children(warnings.into_iter().map(|w| {
                h_flex()
                    .gap_2()
                    .items_start()
                    .child(div().flex_none().mt(px(6.)).size(px(6.)).bg(RED))
                    .child(div().text_sm().text_color(INK).child(w))
            }))
    }

    // ═══════════════════════════════════════════════════════════════
    // RENDER: FOOTER / STATUS BAR
    // ═══════════════════════════════════════════════════════════════
    fn render_footer(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let mono = self.mono(cx);
        let hw = if self.gpu_in_use() {
            self.gpu_devices
                .first()
                .map(|g| g.description.clone())
                .unwrap_or_else(|| "Carte graphique".to_string())
        } else {
            format!("Processeur · {} threads", self.n_threads)
        };

        h_flex()
            .w_full()
            .items_center()
            .justify_between()
            .px_6()
            .py_2()
            .bg(PAPER)
            .border_t_2()
            .border_color(INK)
            .child(
                h_flex()
                    .gap_2()
                    .items_center()
                    .child(div().size(px(6.)).bg(INK))
                    .child(div().text_xs().font_family(mono.clone()).text_color(TEXT_MUTED).child(format!("Prêt · {hw}"))),
            )
            .child(
                h_flex()
                    .gap_3()
                    .items_center()
                    .child(div().text_xs().font_family(mono).text_color(TEXT_MUTED).child("Incrustation prête"))
                    .child(div().text_xs().font_medium().text_color(TEXT_MUTED).child("VoiceBridge")),
            )
    }
}

// ═══════════════════════════════════════════════════════════════
// STYLE HELPERS ("encre, papier, une couleur")
// ═══════════════════════════════════════════════════════════════
type ClickFn = Box<dyn Fn(&ClickEvent, &mut Window, &mut App) + 'static>;

struct MenuItem {
    id: String,
    title: String,
    hint: String,
    right: String,
    selected: bool,
    on_pick: ClickFn,
}

const WHISPER_CHOICES: &[(&str, &str, &str)] = &[
    ("whisper_tiny", "Tiny", "Le plus léger"),
    ("whisper_base", "Base", "Rapide"),
    ("whisper_small", "Small", "Équilibré"),
    ("whisper_medium", "Medium", "Plus précis, plus lent"),
    ("whisper_turbo_q5", "Turbo", "Recommandé · rapide et précis"),
    ("whisper_large_v3", "Large", "Le plus précis, très lourd"),
];

const HIBIKI_CHOICES: &[(&str, &str, &str)] = &[
    (crate::stt::models::HIBIKI_1B_MODEL_ID, "Standard", "Plus léger"),
    (crate::stt::models::HIBIKI_2B_MODEL_ID, "Grand", "Plus précis, plus lourd"),
];

/// Spoken languages offered: automatic detection, then the translation targets.
fn source_languages() -> Vec<(&'static str, &'static str)> {
    let mut list = vec![("auto", "Détection automatique")];
    list.extend_from_slice(support::OFFERED_LANGUAGES);
    list
}

/// Width of the OBS preview (the scene is 1920 x 1080).
const PREVIEW_W: f32 = 560.0;

const TEXT_SWATCHES: &[(&str, &str)] = &[
    ("#ffffff", "Blanc"),
    ("#ffd400", "Jaune"),
    ("#7fd3ff", "Bleu clair"),
    ("#1a1a1a", "Noir"),
];

const ACCENT_SWATCHES: &[(&str, &str)] = &[
    ("#2647d9", "Bleu"),
    ("#38bdf8", "Ciel"),
    ("#e5432f", "Rouge"),
    ("#0e8a5f", "Vert"),
    ("#7a3fd1", "Violet"),
];

/// Option to highlight for a numeric setting: the exact one, else the closest
/// (ties go to the larger). "0" only matches 0, since it means "never".
fn nearest_choice(options: &[(&'static str, &'static str)], value: u32) -> &'static str {
    let mut best: Option<(u32, &'static str)> = None;
    for &(val, _) in options {
        let Ok(v) = val.parse::<u32>() else { continue };
        if v == value {
            return val;
        }
        if v == 0 || value == 0 {
            continue;
        }
        let diff = v.abs_diff(value);
        if best.is_none_or(|(d, _)| diff <= d) {
            best = Some((diff, val));
        }
    }
    best.map(|(_, val)| val).unwrap_or("")
}

/// "#rrggbb" to a colour (white when the text is not a colour).
fn hex_rgba(hex: &str) -> Rgba {
    let digits = hex.trim().trim_start_matches('#');
    match u32::from_str_radix(digits, 16) {
        Ok(v) if digits.len() == 6 => rgba_hex(v),
        _ => WHITE,
    }
}

/// Meter position (0-100) for an RMS level: speech sits around 0.01-0.2, so a
/// square root keeps quiet voices visible.
fn level_pct(rms: f32) -> f32 {
    (rms.max(0.0).sqrt() * 160.0).min(100.0)
}

/// Devices already used, as (name, loopback).
fn used_devices(audio: &AudioConfig) -> Vec<(String, bool)> {
    let mut used: Vec<(String, bool)> = audio.extra_sources.iter().map(|s| (s.device_name.clone(), s.loopback)).collect();
    if let Some(main) = &audio.device_name {
        used.push((main.clone(), false));
    }
    used
}

fn set_source_label(audio: &mut AudioConfig, source_id: &str, label: String) {
    if source_id == MAIN_SOURCE_ID {
        audio.speaker_label = label;
    } else if let Some(s) = audio.extra_sources.iter_mut().find(|s| s.id == source_id) {
        s.label = label;
    }
}

struct SrtEntry {
    /// Local time "HH:MM:SS" when the sentence was published.
    clock: String,
    original: String,
    translated: String,
}

fn clock_seconds(clock: &str) -> Option<u32> {
    let mut parts = clock.split(':').map(|p| p.trim().parse::<u32>().ok());
    let (h, m, s) = (parts.next()??, parts.next()??, parts.next()??);
    Some(h * 3600 + m * 60 + s)
}

fn srt_time(ms: u64) -> String {
    format!("{:02}:{:02}:{:02},{:03}", ms / 3_600_000, (ms / 60_000) % 60, (ms / 1000) % 60, ms % 1000)
}

/// SubRip file from the history. Times start at 0 with the first sentence; each
/// subtitle stays until the next one (at most 6 s, at least 1.5 s).
fn build_srt(entries: &[SrtEntry]) -> String {
    let first = entries.first().and_then(|e| clock_seconds(&e.clock)).unwrap_or(0);
    let start_ms = |e: &SrtEntry, fallback: u64| -> u64 {
        match clock_seconds(&e.clock) {
            // Past midnight the clock wraps around.
            Some(s) => (if s >= first { s - first } else { s + 86_400 - first }) as u64 * 1000,
            None => fallback,
        }
    };
    let mut out = String::new();
    let mut prev_start = 0u64;
    for (i, e) in entries.iter().enumerate() {
        let start = start_ms(e, prev_start).max(prev_start);
        let next = entries.get(i + 1).map(|n| start_ms(n, start + 3000)).unwrap_or(start + 4000);
        let end = next.clamp(start + 1500, start + 6000);
        prev_start = start;
        out.push_str(&format!("{}\n{} --> {}\n", i + 1, srt_time(start), srt_time(end)));
        let original = e.original.trim();
        let translated = e.translated.trim();
        if !original.is_empty() {
            out.push_str(original);
            out.push('\n');
        }
        if !translated.is_empty() && translated != original {
            out.push_str(translated);
            out.push('\n');
        }
        out.push('\n');
    }
    out
}

/// Documents folder (or home, or the app folder) for exported files.
fn export_dir() -> PathBuf {
    let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(PathBuf::from);
    match home {
        Some(h) if h.join("Documents").is_dir() => h.join("Documents"),
        Some(h) if h.is_dir() => h,
        _ => std::env::current_dir().unwrap_or_default(),
    }
}

/// Whether the source list, an error or a level changed enough to redraw.
fn sources_differ(a: &HashMap<String, SourceStatus>, b: &HashMap<String, SourceStatus>) -> bool {
    a.len() != b.len()
        || b.iter().any(|(id, new)| match a.get(id) {
            None => true,
            Some(old) => old.error != new.error || old.device != new.device || (old.level - new.level).abs() > 0.002,
        })
}

fn obs_row(label: &'static str, control: impl IntoElement) -> Div {
    h_flex()
        .w_full()
        .items_center()
        .gap_4()
        .child(div().w(px(170.)).flex_none().text_sm().font_semibold().text_color(INK).child(label))
        .child(div().flex_1().child(control))
}

fn format_size(mb: u32) -> String {
    if mb >= 1000 {
        format!("{:.1} Go", mb as f32 / 1000.0).replace('.', ",")
    } else if mb > 0 {
        format!("{} Mo", mb)
    } else {
        String::new()
    }
}

/// Offset shadow with no blur: the "paper cut-out" look.
fn hard_shadow(d: f32) -> Vec<BoxShadow> {
    vec![BoxShadow::new(px(d), px(d), INK.into())]
}

fn card() -> Div {
    v_flex()
        .w_full()
        .bg(WHITE)
        .border_2()
        .border_color(INK)
        .shadow(hard_shadow(4.))
        .p_5()
        .gap_4()
}

fn section_title(title: &'static str) -> Div {
    div().text_base().font_semibold().text_color(INK).child(title)
}

fn info_dot(id: &'static str, tip: &'static str) -> impl IntoElement {
    div()
        .id(id)
        .size(px(16.))
        .flex()
        .flex_none()
        .items_center()
        .justify_center()
        .rounded_full()
        .border_1()
        .border_color(TEXT_MUTED)
        .text_size(px(10.))
        .font_bold()
        .text_color(TEXT_MUTED)
        .cursor_pointer()
        .child("i")
        .tooltip(move |window, cx| Tooltip::new(tip).build(window, cx))
}

fn title_with_info(title: &'static str, id: &'static str, tip: &'static str) -> impl IntoElement {
    h_flex().gap_1p5().items_center().child(section_title(title)).child(info_dot(id, tip))
}

fn title_with_info_sm(title: &'static str, id: &'static str, tip: &'static str) -> impl IntoElement {
    h_flex()
        .gap_1p5()
        .items_center()
        .child(div().text_sm().font_semibold().text_color(INK).child(title))
        .child(info_dot(id, tip))
}

#[derive(Clone, Copy)]
enum Btn {
    Primary,
    Danger,
    Neutral,
    Ghost,
}

fn btn_colors(kind: Btn) -> (Rgba, Rgba) {
    match kind {
        Btn::Primary => (BLUE, WHITE),
        Btn::Danger => (RED, WHITE),
        Btn::Neutral => (GREY, INK),
        Btn::Ghost => (WHITE, INK),
    }
}

fn btn(id: impl Into<ElementId>, label: impl Into<SharedString>, kind: Btn) -> Stateful<Div> {
    let (bg, fg) = btn_colors(kind);
    h_flex()
        .id(id)
        .items_center()
        .justify_center()
        .gap_2()
        .px_4()
        .py_1p5()
        .bg(bg)
        .border_2()
        .border_color(INK)
        .shadow(hard_shadow(3.))
        .cursor_pointer()
        .active(|s| s.shadow(Vec::new()))
        .text_sm()
        .font_semibold()
        .text_color(fg)
        .child(label.into())
}

fn btn_sm(id: impl Into<ElementId>, label: impl Into<SharedString>, kind: Btn) -> Stateful<Div> {
    let (bg, fg) = btn_colors(kind);
    h_flex()
        .id(id)
        .items_center()
        .justify_center()
        .gap_1p5()
        .px_3()
        .py_1()
        .bg(bg)
        .border_2()
        .border_color(INK)
        .shadow(hard_shadow(2.))
        .cursor_pointer()
        .active(|s| s.shadow(Vec::new()))
        .text_xs()
        .font_semibold()
        .text_color(fg)
        .child(label.into())
}

fn option_card(id: impl Into<ElementId>, title: &'static str, hint: impl Into<SharedString>, selected: bool) -> Stateful<Div> {
    let hint: SharedString = hint.into();
    div()
        .id(id)
        .flex_1()
        .min_w_0()
        .p_3()
        .cursor_pointer()
        .border_2()
        .border_color(if selected { BLUE } else { GREY })
        .bg(if selected { BLUE_TINT } else { WHITE })
        .when(!selected, |el| el.hover(|s| s.border_color(INK)))
        .child(
            v_flex()
                .gap_0p5()
                .child(
                    div()
                        .text_sm()
                        .font_semibold()
                        .text_color(if selected { BLUE } else { INK })
                        .child(title),
                )
                .when(!hint.is_empty(), |el| el.child(div().text_xs().text_color(TEXT_MUTED).child(hint))),
        )
}

fn segmented(items: Vec<(String, &'static str, bool, ClickFn)>) -> impl IntoElement {
    let n = items.len();
    h_flex()
        .w_full()
        .bg(WHITE)
        .border_2()
        .border_color(INK)
        .children(items.into_iter().enumerate().map(move |(i, (id, label, sel, on_click))| {
            div()
                .id(SharedString::from(id))
                .flex_1()
                .py_1p5()
                .flex()
                .justify_center()
                .cursor_pointer()
                .when(i + 1 < n, |d| d.border_r_2().border_color(INK))
                .bg(if sel { BLUE } else { WHITE })
                .when(!sel, |d| d.hover(|s| s.bg(PAPER)))
                .text_sm()
                .font_semibold()
                .text_color(if sel { WHITE } else { INK })
                .on_click(on_click)
                .child(label)
        }))
}

fn toggle(id: &'static str, on: bool) -> Stateful<Div> {
    div()
        .id(id)
        .flex_none()
        .w(px(46.))
        .h(px(26.))
        .p(px(3.))
        .flex()
        .items_center()
        .when(on, |d| d.justify_end())
        .bg(if on { BLUE } else { GREY })
        .border_2()
        .border_color(INK)
        .cursor_pointer()
        .child(div().size(px(14.)).bg(WHITE).border_1().border_color(INK))
}

fn toggle_sm(id: impl Into<ElementId>, on: bool) -> Stateful<Div> {
    div()
        .id(id)
        .flex_none()
        .w(px(36.))
        .h(px(20.))
        .p(px(2.))
        .flex()
        .items_center()
        .when(on, |d| d.justify_end())
        .bg(if on { BLUE } else { GREY })
        .border_2()
        .border_color(INK)
        .cursor_pointer()
        .child(div().size(px(10.)).bg(WHITE).border_1().border_color(INK))
}

/// Windows 95 style progress bar made of blocks.
fn block_progress(pct: f32, blocks: usize) -> impl IntoElement {
    let filled = ((pct.clamp(0.0, 100.0) / 100.0) * blocks as f32).round() as usize;
    h_flex()
        .w_full()
        .gap(px(3.))
        .p(px(3.))
        .bg(WHITE)
        .border_2()
        .border_color(INK)
        .children((0..blocks).map(move |i| div().flex_1().h(px(12.)).when(i < filled, |d| d.bg(BLUE))))
}

impl Focusable for VoiceBridgeApp {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

impl Render for VoiceBridgeApp {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.ensure_name_inputs(window, cx);
        v_flex()
            .size_full()
            .bg(PAPER)
            .child(self.render_titlebar(cx))
            .child(self.render_action_row(cx))
            .child(self.render_tabs_bar(cx))
            .child(
                div().flex_1().min_h_0().child(match self.active_tab {
                    GuiTab::Direct => self.render_direct_tab(cx).into_any_element(),
                    GuiTab::Modeles => self.render_modeles_tab(cx).into_any_element(),
                    GuiTab::Langues => self.render_langues_tab(cx).into_any_element(),
                    GuiTab::AudioVad => self.render_audio_tab(cx).into_any_element(),
                    GuiTab::Incrustation => self.render_incrustation_tab(cx).into_any_element(),
                }),
            )
            .child(self.render_footer(cx))
    }
}

/// Locates `scripts/asr_server.py` across dev workspaces, macOS `.app` bundles (`Contents/Resources`),
/// Linux `.deb` FHS installs (`/usr/share/voicebridge`), Windows `Program Files`, or extracts the
/// embedded copy into the writable application data directory for standalone single-file `.exe` runs.
fn resolve_asr_script_path() -> PathBuf {
    let local_rel = PathBuf::from("scripts").join("asr_server.py");
    if local_rel.is_file() {
        return local_rel;
    }

    if let Ok(exe_path) = std::env::current_exe()
        && let Some(exe_dir) = exe_path.parent() {
            // Windows installer / portable directory beside binary
            let beside_exe = exe_dir.join("scripts").join("asr_server.py");
            if beside_exe.is_file() {
                return beside_exe;
            }
            // macOS VoiceBridge.app/Contents/Resources/scripts/asr_server.py
            if let Some(contents_dir) = exe_dir.parent() {
                let bundle_res = contents_dir
                    .join("Resources")
                    .join("scripts")
                    .join("asr_server.py");
                if bundle_res.is_file() {
                    return bundle_res;
                }
            }
        }

    #[cfg(target_os = "linux")]
    {
        let deb_path = PathBuf::from("/usr/share/voicebridge/scripts/asr_server.py");
        if deb_path.is_file() {
            return deb_path;
        }
    }

    // Fallback for standalone single-file executables: materialize embedded asr_server.py
    const EMBEDDED_ASR_SERVER_PY: &str = include_str!("../../scripts/asr_server.py");
    if std::fs::create_dir_all("scripts").is_ok() {
        let _ = std::fs::write(&local_rel, EMBEDDED_ASR_SERVER_PY);
    }
    local_rel
}

/// Resolves a working Python 3 interpreter across macOS, Linux, and Windows.
/// Checks local virtual environments first, then probes system commands with `--version`
/// (avoiding Windows Microsoft Store `python3.exe` stubs that exit with code 9009).
fn resolve_python_command() -> (String, Vec<String>) {
    #[cfg(windows)]
    let venv_candidates = [
        std::path::Path::new(".venv").join("Scripts").join("python.exe"),
        std::path::Path::new("venv").join("Scripts").join("python.exe"),
    ];
    #[cfg(not(windows))]
    let venv_candidates = [
        std::path::Path::new(".venv").join("bin").join("python3"),
        std::path::Path::new(".venv").join("bin").join("python"),
        std::path::Path::new("venv").join("bin").join("python3"),
        std::path::Path::new("venv").join("bin").join("python"),
    ];

    for venv_py in &venv_candidates {
        if venv_py.is_file() {
            return (venv_py.to_string_lossy().into_owned(), Vec::new());
        }
    }

    #[cfg(windows)]
    let system_candidates: &[(&str, &[&str])] = &[
        ("python", &[]),
        ("py", &["-3"]),
        ("python3", &[]),
    ];
    #[cfg(not(windows))]
    let system_candidates: &[(&str, &[&str])] = &[
        ("python3", &[]),
        ("python", &[]),
    ];

    for (bin, prefix_args) in system_candidates {
        let mut probe = std::process::Command::new(bin);
        probe
            .args(*prefix_args)
            .arg("--version")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            probe.creation_flags(CREATE_NO_WINDOW);
        }

        if let Ok(status) = probe.status()
            && status.success() {
                return (
                    (*bin).to_string(),
                    prefix_args.iter().map(|s| (*s).to_string()).collect(),
                );
            }
    }

    #[cfg(windows)]
    {
        ("python".to_string(), Vec::new())
    }
    #[cfg(not(windows))]
    {
        ("python3".to_string(), Vec::new())
    }
}

#[cfg(unix)]
unsafe extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
}

/// Gracefully stops the local Python ASR server (sending SIGTERM first on Unix so Uvicorn and
/// Python's `multiprocessing.resource_tracker` release semaphores cleanly before falling back to kill).
fn terminate_asr_child(child: &mut std::process::Child) {
    #[cfg(unix)]
    {
        unsafe {
            const SIGTERM: i32 = 15;
            let _ = kill(child.id() as i32, SIGTERM);
        }
        for _ in 0..30 {
            if let Ok(Some(_)) = child.try_wait() {
                return;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

impl Drop for VoiceBridgeApp {
    fn drop(&mut self) {
        self.state.is_shutting_down.store(true, Ordering::SeqCst);
        self.state.is_recording.store(false, Ordering::SeqCst);

        if let Ok(mut guard) = self.local_asr_child.lock()
            && let Some(mut child) = guard.take() {
                terminate_asr_child(&mut child);
                tracing::info!("Serveur ASR local arrêté lors de la fermeture de VoiceBridge.");
            }

        // Explicitly release Metal GPU residency sets before AppKit's `-[NSApplication terminate:]`
        // calls C `exit()`, avoiding `GGML_ASSERT([rsets->data count] == 0)` in `ggml_metal_rsets_free`.
        self.state.shutdown_sync();
    }
}

// Main GUI Entrypoint
pub fn run_gui(
    state: AppState,
    tokio_handle: tokio::runtime::Handle,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    struct AppAssets;

    impl gpui_kit::AssetSource for AppAssets {
        fn load(
            &self,
            path: &str,
        ) -> Result<std::option::Option<std::borrow::Cow<'static, [u8]>>, gpui_kit::private::anyhow::Error> {
            if path == "docs/logo.png" || path == "logo.png" {
                const LOGO_PNG: &[u8] = include_bytes!("../../docs/logo.png");
                return Ok(Some(std::borrow::Cow::Borrowed(LOGO_PNG)));
            }
            AllAssets.load(path)
        }

        fn list(
            &self,
            path: &str,
        ) -> Result<Vec<SharedString>, gpui_kit::private::anyhow::Error> {
            let mut list = AllAssets.list(path)?;
            if path.is_empty() || path == "docs" {
                list.push(SharedString::from("docs/logo.png"));
            }
            Ok(list)
        }
    }

    let app = gpui_kit::application().with_assets(AppAssets);

    app.run(move |cx| {
        gpui_kit::init(cx);
        gpui_kit::component::theme::Theme::change(gpui_kit::component::theme::ThemeMode::Light, None, cx);

        let state_for_quit = state.clone();
        cx.on_app_quit(move |_| {
            let st = state_for_quit.clone();
            async move {
                st.shutdown_sync();
            }
        })
        .detach();

        cx.on_window_closed(|cx, _| {
            if cx.windows().is_empty() {
                cx.quit();
            }
        })
        .detach();

        let window_options = WindowOptions {
            window_bounds: Some(WindowBounds::centered(size(px(1120.), px(780.)), cx)),
            window_min_size: Some(size(px(860.), px(580.))),
            ..TitleBar::window_options()
        };

        gpui_kit::open_window(window_options, cx, |window, cx| {
            cx.new(|cx| VoiceBridgeApp::new(state, tokio_handle, window, cx))
        })
        .expect("Failed to open VoiceBridge GPUI window");
    });

    Ok(())
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_colours_parse_and_fall_back_to_white() {
        let c = hex_rgba("#2647d9");
        assert!((c.r - 0x26 as f32 / 255.0).abs() < 1e-6);
        assert!((c.b - 0xd9 as f32 / 255.0).abs() < 1e-6);
        assert_eq!(hex_rgba("pas une couleur"), WHITE);
        assert_eq!(hex_rgba("#fff"), WHITE);
    }

    #[test]
    fn level_meter_is_readable_for_quiet_voices() {
        assert_eq!(level_pct(0.0), 0.0);
        assert_eq!(level_pct(-1.0), 0.0);
        assert!(level_pct(0.02) > 20.0, "a quiet voice must move the meter");
        assert_eq!(level_pct(1.0), 100.0);
    }

    #[test]
    fn srt_export_is_valid_subrip() {
        let entries = vec![
            SrtEntry { clock: "23:59:58".into(), original: "Bonjour".into(), translated: "Hello".into() },
            SrtEntry { clock: "00:00:01".into(), original: "Ça va ?".into(), translated: "Ça va ?".into() },
            SrtEntry { clock: "00:00:30".into(), original: "Fin".into(), translated: "End".into() },
        ];
        let srt = build_srt(&entries);
        let blocks: Vec<&str> = srt.trim_end().split("\n\n").collect();
        assert_eq!(blocks.len(), 3);
        assert_eq!(blocks[0], "1\n00:00:00,000 --> 00:00:03,000\nBonjour\nHello");
        // Past midnight, same text in both lines is written once.
        assert_eq!(blocks[1], "2\n00:00:03,000 --> 00:00:09,000\nÇa va ?");
        assert!(blocks[2].starts_with("3\n00:00:32,000 --> 00:00:36,000"));
        assert_eq!(srt_time(3_723_004), "01:02:03,004");
        assert_eq!(clock_seconds("01:02:03"), Some(3723));
        assert_eq!(clock_seconds("n/a"), None);
    }

    #[test]
    fn devices_in_use_and_labels() {
        let mut audio = AudioConfig {
            device_name: Some("Mic".into()),
            extra_sources: vec![AudioSourceConfig {
                id: "a".into(),
                device_name: "Haut-parleurs".into(),
                loopback: true,
                label: String::new(),
                enabled: true,
            }],
            ..AudioConfig::default()
        };
        let used = used_devices(&audio);
        assert!(used.contains(&("Mic".to_string(), false)));
        assert!(used.contains(&("Haut-parleurs".to_string(), true)));
        set_source_label(&mut audio, MAIN_SOURCE_ID, "Alex".into());
        set_source_label(&mut audio, "a", "Discord".into());
        set_source_label(&mut audio, "inconnu", "x".into());
        assert_eq!(audio.speaker_label, "Alex");
        assert_eq!(audio.extra_sources[0].label, "Discord");
    }

    #[test]
    fn source_changes_trigger_a_redraw_only_when_visible() {
        let st = |level: f32, error: Option<&str>| SourceStatus {
            device: "Mic".into(),
            error: error.map(str::to_string),
            level,
        };
        let a: HashMap<String, SourceStatus> = [("main".to_string(), st(0.1, None))].into();
        let tiny: HashMap<String, SourceStatus> = [("main".to_string(), st(0.1005, None))].into();
        let louder: HashMap<String, SourceStatus> = [("main".to_string(), st(0.2, None))].into();
        let broken: HashMap<String, SourceStatus> = [("main".to_string(), st(0.1, Some("débranché")))].into();
        assert!(!sources_differ(&a, &tiny));
        assert!(sources_differ(&a, &louder));
        assert!(sources_differ(&a, &broken));
        assert!(sources_differ(&a, &HashMap::new()));
    }

    #[test]
    fn closest_overlay_choice_is_highlighted() {
        const SIZES: &[(&str, &str)] = &[("28", ""), ("36", ""), ("48", ""), ("64", "")];
        const FADES: &[(&str, &str)] = &[("0", ""), ("3", ""), ("6", ""), ("12", "")];
        assert_eq!(nearest_choice(SIZES, 36), "36");
        assert_eq!(nearest_choice(SIZES, 32), "36", "older default size");
        assert_eq!(nearest_choice(SIZES, 90), "64");
        assert_eq!(nearest_choice(FADES, 0), "0");
        assert_eq!(nearest_choice(FADES, 1), "3", "a short fade is not 'never'");
        assert_eq!(nearest_choice(FADES, 120), "12");
        assert_eq!(nearest_choice(FADES, ObsConfig::default().fade_timeout_secs), "6");
        assert_eq!(nearest_choice(SIZES, ObsConfig::default().font_size), "36");
    }

    #[test]
    fn sizes_and_language_lists() {
        assert_eq!(format_size(547), "547 Mo");
        assert_eq!(format_size(1600), "1,6 Go");
        assert_eq!(format_size(0), "");
        let langs = source_languages();
        assert_eq!(langs[0].0, "auto");
        assert_eq!(langs.len(), support::OFFERED_LANGUAGES.len() + 1);
    }

    #[test]
    fn model_choices_exist_in_the_catalog() {
        let catalog = get_available_models();
        for (id, _, _) in WHISPER_CHOICES.iter().chain(HIBIKI_CHOICES.iter()) {
            assert!(catalog.iter().any(|m| m.id == *id), "{id} missing from the catalog");
        }
    }
}
