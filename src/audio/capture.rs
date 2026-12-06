use super::resampler::{calculate_rms, downmix_to_mono};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, StreamConfig};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;
use tokio::sync::mpsc::UnboundedSender;

pub struct AudioDeviceManager;

#[derive(Debug, Clone, serde::Serialize)]
pub struct DeviceInfo {
    pub name: String,
    pub is_default: bool,
}

impl AudioDeviceManager {
    pub fn list_input_devices() -> Vec<DeviceInfo> {
        let host = cpal::default_host();
        let default_device_name = host.default_input_device().map(|d| d.to_string());

        let mut devices = Vec::new();
        if let Ok(input_devices) = host.input_devices() {
            for device in input_devices {
                let name = device.to_string();
                let is_default = default_device_name.as_ref() == Some(&name);
                devices.push(DeviceInfo { name, is_default });
            }
        }
        devices
    }

    /// Output devices whose sound can be recorded ("loopback"). Only Windows (WASAPI)
    /// supports this; on macOS and Linux, virtual devices such as BlackHole or
    /// PulseAudio monitors already show up as inputs.
    pub fn list_loopback_devices() -> Vec<DeviceInfo> {
        if !Self::loopback_supported() {
            return Vec::new();
        }
        let host = cpal::default_host();
        let default_name = host.default_output_device().map(|d| d.to_string());
        let mut devices = Vec::new();
        if let Ok(outputs) = host.output_devices() {
            for device in outputs {
                let name = device.to_string();
                let is_default = default_name.as_ref() == Some(&name);
                devices.push(DeviceInfo { name, is_default });
            }
        }
        devices
    }

    pub fn loopback_supported() -> bool {
        cfg!(target_os = "windows")
    }
}

/// Mono samples from one source, at the device's native rate.
#[derive(Debug)]
pub struct AudioChunk {
    pub source: Arc<str>,
    pub rate: u32,
    pub samples: Vec<f32>,
}

/// Where a capture sends its samples and levels.
struct Sink {
    source: Arc<str>,
    rate: u32,
    tx: UnboundedSender<AudioChunk>,
    rms_tx: Option<tokio::sync::watch::Sender<f32>>,
    level: Arc<AtomicU32>,
    running: Arc<AtomicBool>,
}

impl Sink {
    fn push(&self, mono: Vec<f32>) {
        if !self.running.load(Ordering::Relaxed) {
            return;
        }
        let rms = calculate_rms(&mono);
        self.level.store(rms.to_bits(), Ordering::Relaxed);
        if let Some(rtx) = &self.rms_tx {
            let _ = rtx.send(rms);
        }
        let _ = self.tx.send(AudioChunk { source: self.source.clone(), rate: self.rate, samples: mono });
    }
}

/// Live capture of one device. The CPAL callback only down-mixes to mono and forwards
/// the samples at the device's native rate; resampling happens off the real-time thread.
pub struct AudioCapture {
    _stream: cpal::Stream,
    is_running: Arc<AtomicBool>,
    device_name: String,
    failed: Arc<AtomicBool>,
}

pub struct CaptureRequest<'a> {
    pub source: Arc<str>,
    pub device_name: Option<&'a str>,
    /// Record what an output device plays (Windows only).
    pub loopback: bool,
    /// Use the default input when the named device is missing (main microphone only).
    pub fallback_to_default: bool,
    pub audio_tx: UnboundedSender<AudioChunk>,
    pub rms_tx: Option<tokio::sync::watch::Sender<f32>>,
    pub level: Arc<AtomicU32>,
    /// Set when the stream reports an error (device unplugged...).
    pub failed: Arc<AtomicBool>,
}

impl AudioCapture {
    pub fn start(req: CaptureRequest<'_>) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let host = cpal::default_host();
        let wanted = req.device_name.map(str::trim).filter(|n| !n.is_empty());

        let (device, default_config) = if req.loopback {
            if !AudioDeviceManager::loopback_supported() {
                return Err("la capture du son de l'ordinateur n'est disponible que sous Windows".into());
            }
            let device = match wanted {
                Some(name) => host
                    .output_devices()?
                    .find(|d| d.to_string() == name)
                    .ok_or_else(|| format!("sortie audio « {name} » introuvable"))?,
                None => host.default_output_device().ok_or("aucune sortie audio par défaut")?,
            };
            // WASAPI records an output device when it is opened as an input.
            let config = device.default_output_config()?;
            (device, config)
        } else {
            let found = match wanted {
                Some(name) => host.input_devices()?.find(|d| d.to_string() == name),
                None => None,
            };
            let device = match (found, wanted) {
                (Some(d), _) => d,
                (None, Some(name)) if !req.fallback_to_default => {
                    return Err(format!("périphérique « {name} » introuvable").into());
                }
                (None, name) => {
                    if let Some(name) = name {
                        tracing::warn!(
                            "Périphérique audio « {} » introuvable : utilisation de l'entrée par défaut.",
                            name
                        );
                    }
                    host.default_input_device().ok_or("aucune entrée audio par défaut")?
                }
            };
            let config = device.default_input_config()?;
            (device, config)
        };

        let device_name = device.to_string();
        let sample_format = default_config.sample_format();
        let config: StreamConfig = default_config.into();
        let source_rate = config.sample_rate;
        let channels = config.channels as usize;
        tracing::info!(
            "Source audio « {} » : {}{} ({} Hz, {} canaux, {:?})",
            req.source,
            device_name,
            if req.loopback { " [son de l'ordinateur]" } else { "" },
            source_rate,
            channels,
            sample_format
        );

        let is_running = Arc::new(AtomicBool::new(true));
        let sink = Arc::new(Sink {
            source: req.source.clone(),
            rate: source_rate,
            tx: req.audio_tx,
            rms_tx: req.rms_tx,
            level: req.level,
            running: is_running.clone(),
        });
        let source_name = req.source.clone();
        let failed = req.failed.clone();
        let mut last_glitch_log: Option<std::time::Instant> = None;
        let err_fn = move |err: cpal::Error| {
            if stream_error_is_fatal(err.kind()) {
                tracing::error!("Erreur du flux audio « {} » : {}", source_name, err);
                failed.store(true, Ordering::Relaxed);
            } else if last_glitch_log.is_none_or(|t| t.elapsed() > std::time::Duration::from_secs(30)) {
                // Glitches (xruns, rerouting) keep the stream running: no reopen, quiet log.
                tracing::warn!("Petite coupure du flux audio « {} » : {}", source_name, err);
                last_glitch_log = Some(std::time::Instant::now());
            }
        };

        let stream = match sample_format {
            SampleFormat::F32 => {
                let s = sink.clone();
                device.build_input_stream(
                    config,
                    move |data: &[f32], _: &cpal::InputCallbackInfo| s.push(downmix_to_mono(data, channels)),
                    err_fn,
                    None,
                )?
            }
            SampleFormat::I16 => {
                let s = sink.clone();
                device.build_input_stream(
                    config,
                    move |data: &[i16], _: &cpal::InputCallbackInfo| {
                        let f: Vec<f32> = data.iter().map(|&x| x as f32 / 32768.0).collect();
                        s.push(downmix_to_mono(&f, channels))
                    },
                    err_fn,
                    None,
                )?
            }
            SampleFormat::U16 => {
                let s = sink.clone();
                device.build_input_stream(
                    config,
                    move |data: &[u16], _: &cpal::InputCallbackInfo| {
                        let f: Vec<f32> = data.iter().map(|&x| (x as f32 - 32768.0) / 32768.0).collect();
                        s.push(downmix_to_mono(&f, channels))
                    },
                    err_fn,
                    None,
                )?
            }
            SampleFormat::I32 => {
                let s = sink.clone();
                device.build_input_stream(
                    config,
                    move |data: &[i32], _: &cpal::InputCallbackInfo| {
                        let f: Vec<f32> = data.iter().map(|&x| x as f32 / 2_147_483_648.0).collect();
                        s.push(downmix_to_mono(&f, channels))
                    },
                    err_fn,
                    None,
                )?
            }
            other => return Err(format!("format audio non pris en charge : {other:?}").into()),
        };

        stream.play()?;

        Ok(Self { _stream: stream, is_running, device_name, failed: req.failed })
    }

    /// Name of the device actually opened (after a fallback to the default input).
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Whether the stream stopped with an error.
    pub fn has_failed(&self) -> bool {
        self.failed.load(Ordering::Relaxed)
    }

    pub fn set_active(&self, active: bool) {
        self.is_running.store(active, Ordering::Relaxed);
    }
}

/// Whether a stream error means the stream stopped (the hub then reopens it). Xruns
/// and automatic rerouting only cause a glitch: reopening would cut more audio.
fn stream_error_is_fatal(kind: cpal::ErrorKind) -> bool {
    !matches!(kind, cpal::ErrorKind::Xrun | cpal::ErrorKind::DeviceChanged | cpal::ErrorKind::RealtimeDenied)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_glitches_do_not_reopen_the_device() {
        assert!(!stream_error_is_fatal(cpal::ErrorKind::Xrun));
        assert!(!stream_error_is_fatal(cpal::ErrorKind::DeviceChanged));
        assert!(!stream_error_is_fatal(cpal::ErrorKind::RealtimeDenied));
        assert!(stream_error_is_fatal(cpal::ErrorKind::DeviceNotAvailable));
        assert!(stream_error_is_fatal(cpal::ErrorKind::StreamInvalidated));
        assert!(stream_error_is_fatal(cpal::ErrorKind::BackendError));
    }
}
