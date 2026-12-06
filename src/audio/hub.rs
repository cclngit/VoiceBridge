//! Owns every live capture (main microphone, extra microphones, virtual cables,
//! loopback of what the PC plays) on one dedicated thread, so sources can be added,
//! changed or removed while the app runs. CPAL streams are not `Send` on every
//! platform: they are created and dropped on that thread only.

use super::capture::{AudioCapture, AudioChunk, CaptureRequest};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{channel, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc::UnboundedSender;

/// What to open for one source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceSpec {
    pub id: String,
    /// None = system default input.
    pub device_name: Option<String>,
    pub loopback: bool,
}

/// Live state of one source, for the interfaces.
#[derive(Debug, Clone, Default)]
pub struct SourceStatus {
    /// Device actually opened.
    pub device: String,
    pub error: Option<String>,
    /// Last RMS level (0..1).
    pub level: f32,
}

enum HubCmd {
    Apply(Vec<SourceSpec>),
    SetActive(bool),
    Shutdown,
}

struct Shared {
    status: Mutex<HashMap<String, (SourceStatus, Arc<AtomicU32>)>>,
}

/// Which running sources to stop (removed or changed) and which wanted sources to
/// open (new, changed, or not running because they failed before).
pub fn plan_changes(running: &[SourceSpec], wanted: &[SourceSpec]) -> (Vec<String>, Vec<SourceSpec>) {
    let stop = running.iter().filter(|r| !wanted.contains(r)).map(|r| r.id.clone()).collect();
    let mut start: Vec<SourceSpec> = Vec::new();
    for w in wanted {
        if !running.contains(w) && !start.iter().any(|s| s.id == w.id) {
            start.push(w.clone());
        }
    }
    (stop, start)
}

pub struct CaptureHub {
    cmd_tx: Mutex<Sender<HubCmd>>,
    shared: Arc<Shared>,
}

/// State owned by the capture thread.
struct HubWorker {
    main_id: String,
    audio_tx: UnboundedSender<AudioChunk>,
    rms_tx: tokio::sync::watch::Sender<f32>,
    shared: Arc<Shared>,
    running: HashMap<String, (SourceSpec, AudioCapture)>,
    wanted: Vec<SourceSpec>,
    active: bool,
}

impl HubWorker {
    fn set_status(&self, id: &str, status: SourceStatus, level: Arc<AtomicU32>) {
        let mut map = self.shared.status.lock().unwrap_or_else(|e| e.into_inner());
        map.insert(id.to_string(), (status, level));
    }

    /// Open one source. `retry` keeps repeated failures out of the error log.
    fn open(&mut self, spec: &SourceSpec, retry: bool) {
        let level = Arc::new(AtomicU32::new(0));
        let is_main = spec.id == self.main_id;
        let res = AudioCapture::start(CaptureRequest {
            source: Arc::from(spec.id.as_str()),
            device_name: spec.device_name.as_deref(),
            loopback: spec.loopback,
            fallback_to_default: is_main,
            audio_tx: self.audio_tx.clone(),
            rms_tx: is_main.then(|| self.rms_tx.clone()),
            level: level.clone(),
            failed: Arc::new(AtomicBool::new(false)),
        });
        match res {
            Ok(capture) => {
                if retry {
                    tracing::info!("Source audio « {} » de nouveau disponible.", spec.id);
                }
                capture.set_active(self.active);
                let status = SourceStatus { device: capture.device_name().to_string(), error: None, level: 0.0 };
                self.set_status(&spec.id, status, level);
                self.running.insert(spec.id.clone(), (spec.clone(), capture));
            }
            Err(e) => {
                if retry {
                    tracing::debug!("Source audio « {} » toujours indisponible : {}", spec.id, e);
                } else {
                    tracing::error!("Source audio « {} » indisponible : {}", spec.id, e);
                }
                let status = SourceStatus {
                    device: spec.device_name.clone().unwrap_or_default(),
                    error: Some(e.to_string()),
                    level: 0.0,
                };
                self.set_status(&spec.id, status, level);
            }
        }
    }

    fn apply(&mut self, specs: Vec<SourceSpec>) {
        let current: Vec<SourceSpec> = self.running.values().map(|(s, _)| s.clone()).collect();
        let (to_stop, to_start) = plan_changes(&current, &specs);
        for id in &to_stop {
            self.running.remove(id);
        }
        {
            let mut status = self.shared.status.lock().unwrap_or_else(|e| e.into_inner());
            status.retain(|id, _| specs.iter().any(|s| s.id == *id));
        }
        self.wanted = specs;
        for spec in &to_start {
            self.open(spec, false);
        }
    }

    /// Close streams that died (device unplugged) and retry sources that are not
    /// running, so a microphone plugged back in comes back by itself.
    fn check_health(&mut self) {
        let failed: Vec<String> =
            self.running.iter().filter(|(_, (_, c))| c.has_failed()).map(|(id, _)| id.clone()).collect();
        for id in failed {
            tracing::warn!("Source audio « {} » interrompue : nouvelle tentative.", id);
            self.running.remove(&id);
        }
        let missing: Vec<SourceSpec> =
            self.wanted.iter().filter(|s| !self.running.contains_key(&s.id)).cloned().collect();
        for spec in &missing {
            self.open(spec, true);
        }
    }

    fn set_active(&mut self, on: bool) {
        self.active = on;
        for (_, capture) in self.running.values() {
            capture.set_active(on);
        }
    }
}

const HEALTH_CHECK_EVERY: std::time::Duration = std::time::Duration::from_secs(5);

impl CaptureHub {
    /// Start the capture thread. `rms_tx` receives the level of the main source.
    pub fn start(
        main_id: &str,
        audio_tx: UnboundedSender<AudioChunk>,
        rms_tx: tokio::sync::watch::Sender<f32>,
    ) -> Arc<Self> {
        let (cmd_tx, cmd_rx) = channel::<HubCmd>();
        let shared = Arc::new(Shared { status: Mutex::new(HashMap::new()) });
        let mut worker = HubWorker {
            main_id: main_id.to_string(),
            audio_tx,
            rms_tx,
            shared: shared.clone(),
            running: HashMap::new(),
            wanted: Vec::new(),
            active: true,
        };
        let spawned = std::thread::Builder::new().name("voicebridge-audio-hub".into()).spawn(move || {
            let mut last_check = std::time::Instant::now();
            loop {
                let wait = HEALTH_CHECK_EVERY.saturating_sub(last_check.elapsed());
                match cmd_rx.recv_timeout(wait) {
                    Ok(HubCmd::Apply(specs)) => worker.apply(specs),
                    Ok(HubCmd::SetActive(on)) => worker.set_active(on),
                    Ok(HubCmd::Shutdown) | Err(RecvTimeoutError::Disconnected) => break,
                    Err(RecvTimeoutError::Timeout) => {}
                }
                if last_check.elapsed() >= HEALTH_CHECK_EVERY {
                    worker.check_health();
                    last_check = std::time::Instant::now();
                }
            }
            worker.set_active(false);
            worker.running.clear();
        });
        if let Err(e) = spawned {
            tracing::error!("Impossible de démarrer le thread audio : {e}");
        }
        Arc::new(Self { cmd_tx: Mutex::new(cmd_tx), shared })
    }

    fn send(&self, cmd: HubCmd) {
        if let Ok(tx) = self.cmd_tx.lock() {
            let _ = tx.send(cmd);
        }
    }

    /// Open, change or close sources to match `specs`.
    pub fn apply(&self, specs: Vec<SourceSpec>) {
        self.send(HubCmd::Apply(specs));
    }

    pub fn set_active(&self, active: bool) {
        self.send(HubCmd::SetActive(active));
    }

    pub fn shutdown(&self) {
        self.send(HubCmd::Shutdown);
    }

    /// Current state of every source, with live levels.
    pub fn status(&self) -> HashMap<String, SourceStatus> {
        let status = self.shared.status.lock().unwrap_or_else(|e| e.into_inner());
        status
            .iter()
            .map(|(id, (st, level))| {
                let mut st = st.clone();
                st.level = f32::from_bits(level.load(Ordering::Relaxed));
                (id.clone(), st)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(id: &str, dev: &str, loopback: bool) -> SourceSpec {
        SourceSpec { id: id.into(), device_name: Some(dev.into()), loopback }
    }

    #[test]
    fn unchanged_sources_keep_running() {
        let running = vec![spec("main", "Mic", false), spec("a", "Cable", false)];
        let (stop, start) = plan_changes(&running, &running.clone());
        assert!(stop.is_empty());
        assert!(start.is_empty());
    }

    #[test]
    fn removed_and_changed_sources_restart() {
        let running = vec![spec("main", "Mic", false), spec("a", "Cable", false), spec("b", "Casque", false)];
        let wanted = vec![spec("main", "Mic", false), spec("a", "Cable", true), spec("c", "USB", false)];
        let (stop, start) = plan_changes(&running, &wanted);
        assert_eq!(stop, vec!["a".to_string(), "b".to_string()]);
        assert_eq!(start, vec![spec("a", "Cable", true), spec("c", "USB", false)]);
    }

    #[test]
    fn failed_sources_are_retried_and_ids_deduplicated() {
        let wanted = vec![spec("main", "Mic", false), spec("x", "A", false), spec("x", "B", false)];
        let (stop, start) = plan_changes(&[], &wanted);
        assert!(stop.is_empty());
        assert_eq!(start.len(), 2);
        assert_eq!(start[1], spec("x", "A", false));
    }

    #[test]
    fn hub_reports_missing_devices_without_crashing() {
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        let (rms_tx, _rms_rx) = tokio::sync::watch::channel(0.0f32);
        let hub = CaptureHub::start("main", tx, rms_tx);
        hub.apply(vec![spec("ghost", "__voicebridge_missing_device__", false)]);
        let mut status = None;
        for _ in 0..200 {
            if let Some(s) = hub.status().get("ghost").cloned() {
                status = Some(s);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let status = status.expect("the hub answers");
        assert!(status.error.is_some());
        hub.shutdown();
    }
}
