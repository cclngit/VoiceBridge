use std::path::PathBuf;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;
use std::time::Duration;

use gpui_kit::assets::{AllAssets, IconName};
use gpui_kit::component::{
    h_flex, v_flex,
    notification::Notification,
    scroll::ScrollableElement as _,
    tooltip::Tooltip,
    ActiveTheme as _, Icon, Sizable as _, StyledExt as _, TitleBar, WindowExt as _,
};
use gpui_kit::{
    anchored, deferred, div, img, prelude::FluentBuilder as _, px, relative, size, AnyElement, App,
    AppContext as _, BoxShadow, ClickEvent, ClipboardItem, Context, Div, ElementId, FocusHandle,
    Focusable, InteractiveElement as _, IntoElement, MouseDownEvent, ParentElement as _, Render, Rgba,
    SharedString, Stateful, StatefulInteractiveElement as _, Styled as _, Window, WindowBounds,
    WindowOptions,
};

use crate::audio::AudioDeviceManager;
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
    selected_device: String,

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
        let selected_device = initial_cfg
            .audio
            .device_name
            .clone()
            .unwrap_or_else(|| state.audio_device.clone());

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
            selected_device,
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

                let res = this.update(cx, |this, cx| {
                    this.current_volume = vol;
                    this.is_recording = rec;
                    this.is_downloading = dl.is_downloading;
                    this.download_pct = dl.percent;
                    this.download_msg = dl.status_message.clone();
                    this.download_model_id = dl.model_id.clone();
                    // Keep the GUI in sync with changes made from the web UI / background tasks.
                    this.active_engine = engine;
                    this.active_model_id = model_id;
                    this.translation_engine = trans_engine;
                    this.translation_llm_url = trans_url;
                    if this.configured_source_lang != src || this.configured_target_lang != tgt {
                        this.configured_source_lang = src.clone();
                        this.configured_target_lang = tgt.clone();
                        this.latest_target_lang = tgt.to_uppercase();
                    }
                    this.engine_message = engine_msg;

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
                    cx.notify();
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
        let port = self.state.config.blocking_read().server.port;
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
        let mut srt = String::new();
        for (i, entry) in self.history_entries.iter().rev().enumerate() {
            let idx = i + 1;
            let start = &entry.timestamp;
            srt.push_str(&format!("{}\n{} --> {} [durée: {}ms]\n{}\n{}\n\n",
                idx, start, start, entry.total_duration_ms, entry.original_text, entry.translated_text
            ));
        }

        let out_path = PathBuf::from("subtitles.srt");
        if std::fs::write(&out_path, srt).is_ok() {
            window.push_notification(
                Notification::info("Historique exporté avec succès dans subtitles.srt !"),
                cx,
            );
        } else {
            window.push_notification(
                Notification::error("Erreur lors de l'exportation du fichier SRT."),
                cx,
            );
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

    /// A select box that opens a floating list under itself.
    fn render_dropdown(
        &self,
        key: &'static str,
        label: String,
        items: Vec<MenuItem>,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let open = self.open_menu == Some(key);
        let mono = self.mono(cx);
        let close = self.close_menu_listener(key, cx);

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
                    .child(div().text_sm().font_medium().text_color(INK).child(label))
                    .child(div().text_xs().text_color(INK).child(if open { "▴" } else { "▾" })),
            )
            .when(open, |this| {
                this.child(
                    deferred(
                        anchored().snap_to_window_with_margin(px(8.)).child(
                            v_flex()
                                .occlude()
                                .mt_1()
                                .min_w(px(280.))
                                .p_1()
                                .gap_0p5()
                                .bg(WHITE)
                                .border_2()
                                .border_color(INK)
                                .shadow(hard_shadow(4.))
                                .on_mouse_down_out(close)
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
                    .with_priority(1),
                )
            })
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
                            .child(
                                div()
                                    .id("btn-settings")
                                    .p_1()
                                    .cursor_pointer()
                                    .hover(|s| s.bg(BLUE_DARK))
                                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                        this.active_tab = GuiTab::Modeles;
                                        this.advanced_tab = Some(GuiTab::Modeles);
                                        cx.notify();
                                    }))
                                    .child(Icon::new(IconName::Settings).small().text_color(WHITE)),
                            ),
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
                            this.active_tab = tab;
                            this.advanced_tab = None;
                            this.open_menu = None;
                            cx.notify();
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
        let source_label = SOURCE_LANGUAGES
            .iter()
            .find(|(c, _)| *c == cur_source)
            .map(|(_, n)| n.to_string())
            .unwrap_or_else(|| cur_source.to_uppercase());
        let target_label = TARGET_LANGUAGES
            .iter()
            .find(|(c, _)| *c == cur_target)
            .map(|(_, n)| n.to_string())
            .unwrap_or_else(|| cur_target.to_uppercase());

        let source_items: Vec<MenuItem> = SOURCE_LANGUAGES
            .iter()
            .map(|(code, name)| {
                let code_s = code.to_string();
                let tgt = cur_target.clone();
                MenuItem {
                    id: code_s.clone(),
                    title: name.to_string(),
                    hint: String::new(),
                    right: if *code == "auto" { "AUTO".into() } else { code.to_uppercase() },
                    selected: cur_source == *code,
                    on_pick: Box::new(cx.listener(move |this, _: &ClickEvent, _, cx| {
                        this.open_menu = None;
                        this.set_languages(code_s.clone(), tgt.clone(), cx);
                    })),
                }
            })
            .collect();
        let target_items: Vec<MenuItem> = TARGET_LANGUAGES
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
            .when(self.active_engine == ENGINE_HIBIKI, |this| {
                this.child(
                    div()
                        .px_4()
                        .py_2()
                        .bg(WHITE)
                        .border_1()
                        .border_color(GREY_DARK)
                        .text_xs()
                        .text_color(INK)
                        .child("Traduction simultanée active : Hibiki traduit directement la voix française en anglais."),
                )
            })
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

        let vol_pct = (self.current_volume * 100.0).clamp(0.0, 100.0);
        let mono = self.mono(cx);
        let device_label = if self.selected_device.is_empty() {
            "Micro par défaut".to_string()
        } else {
            self.selected_device.clone()
        };
        let device_items: Vec<MenuItem> = self
            .available_devices
            .iter()
            .map(|dev| {
                let name = dev.clone();
                MenuItem {
                    id: dev.clone(),
                    title: dev.clone(),
                    hint: String::new(),
                    right: String::new(),
                    selected: self.selected_device == *dev,
                    on_pick: Box::new(cx.listener(move |this, _: &ClickEvent, _, cx| {
                        this.selected_device = name.clone();
                        this.open_menu = None;
                        let mut cfg = this.state.config.blocking_write();
                        cfg.audio.device_name = Some(name.clone());
                        let _ = cfg.save_default();
                        cx.notify();
                    })),
                }
            })
            .collect();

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
            .child(
                card()
                    .child(title_with_info(
                        "Microphone",
                        "info-mic",
                        "Le micro utilisé pour vous écouter. La barre doit bouger quand vous parlez.",
                    ))
                    .child(
                        h_flex()
                            .w_full()
                            .gap_4()
                            .items_center()
                            .child(self.render_dropdown("device", device_label, device_items, cx))
                            .child(div().flex_1().child(block_progress(vol_pct.min(100.0), 30)))
                            .child(
                                div()
                                    .w(px(48.))
                                    .text_right()
                                    .text_xs()
                                    .font_family(mono)
                                    .text_color(TEXT_MUTED)
                                    .child(format!("{:.0} %", vol_pct)),
                            ),
                    ),
            )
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
        let port = self.state.config.blocking_read().server.port;
        let obs_url = format!("http://127.0.0.1:{}/obs", port);
        let mono = self.mono(cx);

        v_flex()
            .size_full()
            .p_6()
            .gap_5()
            .overflow_y_scrollbar()
            .child(
                v_flex()
                    .p_6()
                    .bg(GREY)
                    .border_2()
                    .border_color(INK)
                    .shadow(hard_shadow(4.))
                    .gap_4()
                    .items_center()
                    .child(div().text_xs().font_bold().text_color(INK).child("APERÇU DU SOUS-TITRE DANS OBS"))
                    .child(
                        v_flex()
                            .w(px(640.))
                            .p_4()
                            .bg(WHITE)
                            .border_2()
                            .border_color(INK)
                            .gap_2()
                            .items_center()
                            .child(div().text_xl().font_bold().text_color(INK).child(self.latest_source_text.clone()))
                            .child(div().text_lg().font_medium().text_color(BLUE).child(self.latest_trans_text.clone())),
                    ),
            )
            .child(
                h_flex()
                    .gap_4()
                    .child(
                        btn("btn-copy-obs-incrust", "Copier le lien OBS", Btn::Primary)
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
            )
            .child(
                card()
                    .gap_2()
                    .child(section_title("Ajouter dans OBS Studio"))
                    .child(div().text_sm().text_color(INK).child("1. Ajoutez une source « Navigateur »."))
                    .child(
                        h_flex()
                            .gap_1()
                            .child(div().text_sm().text_color(INK).child("2. Collez le lien :"))
                            .child(div().text_sm().font_family(mono).text_color(BLUE).child(obs_url)),
                    )
                    .child(div().text_sm().text_color(INK).child("3. Taille 1920 × 1080. Le fond est transparent.")),
            )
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

const SOURCE_LANGUAGES: &[(&str, &str)] = &[
    ("auto", "Détection automatique"),
    ("fr", "Français"),
    ("en", "Anglais"),
    ("es", "Espagnol"),
    ("de", "Allemand"),
    ("it", "Italien"),
    ("ja", "Japonais"),
    ("zh", "Chinois"),
    ("pt", "Portugais"),
    ("ru", "Russe"),
    ("ar", "Arabe"),
    ("ko", "Coréen"),
];

const TARGET_LANGUAGES: &[(&str, &str)] = &[
    ("en", "Anglais"),
    ("fr", "Français"),
    ("es", "Espagnol"),
    ("de", "Allemand"),
    ("it", "Italien"),
    ("ja", "Japonais"),
    ("zh", "Chinois"),
    ("pt", "Portugais"),
    ("ru", "Russe"),
    ("ar", "Arabe"),
    ("ko", "Coréen"),
];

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
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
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
