/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! OpenAI Videos HTTP API (`/v1/videos`) backed by a filesystem job index and `tinymp4` muxing.

use std::collections::HashMap;
use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::{
    Extension, Json,
    body::{Body, Bytes},
    extract::{Multipart, Path as AxumPath, Request, State},
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokio::sync::OwnedSemaphorePermit;

use super::{
    HttpState,
    diffusion_runtime::{DiffusionEvent, DiffusionGeneration, DiffusionRequest},
    http, images, models,
    protocol::Protocol,
};
use crate::{
    AdmissionError, Error, ExecutionError, Result,
    frontend::images::{ImageInput, ImageSource, RgbImage},
    model::{CoreCapabilities, CoreParameters, VideoOutputVariant},
    scheduler::DiffusionCatalog,
};

/// Default on-disk retention cap for completed video files (4 GiB).
const DEFAULT_VIDEO_MAX_BYTES: u64 = 4 << 30;
/// Default on-disk retention lifetime for video jobs (24 hours).
const DEFAULT_VIDEO_TTL: Duration = Duration::from_secs(24 * 3600);
/// Minimum interval between periodic TTL directory sweeps when tracked bytes fit within `max_bytes`.
const VIDEO_SWEEP_INTERVAL: Duration = Duration::from_secs(60);
/// Bounded per-chunk read size for streaming `GET /v1/videos/{id}/content` responses (64 KiB).
const VIDEO_STREAM_CHUNK_BYTES: usize = 64 << 10;

const UNSUPPORTED_STANDARD_VIDEO_FIELDS: [&str; 7] = [
    "n",
    "quality",
    "output_format",
    "response_format",
    "stream",
    "style",
    "background",
];

const SIZE_ASPECT_WEIGHT: f64 = 1.0;
const SIZE_SCALE_WEIGHT: f64 = 0.25;
const DURATION_WEIGHT: f64 = 1.0;
const FPS_WEIGHT: f64 = 5.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoJobStatus {
    Queued,
    InProgress,
    Completed,
    Failed,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VideoJobError {
    pub code: String,
    pub message: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VideoJobRecord {
    pub id: String,
    pub object: String,
    pub model: String,
    pub status: VideoJobStatus,
    pub progress: u8,
    pub size: String,
    pub seconds: String,
    pub created_at: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completed_at: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<VideoJobError>,
}

struct ActiveVideoJob {
    record: VideoJobRecord,
    cancel_flag: Arc<AtomicBool>,
    cancel_notify: Arc<tokio::sync::Notify>,
    deleted: Arc<AtomicBool>,
}

#[derive(Default)]
struct SweepState {
    tracked_bytes: u64,
    added_during_sweep: u64,
    last_sweep: Option<Instant>,
    sweeping: bool,
    #[cfg(test)]
    sweep_count: u64,
}

struct SweepGuard<'a> {
    state: &'a Mutex<SweepState>,
    disarmed: bool,
}

impl Drop for SweepGuard<'_> {
    fn drop(&mut self) {
        if !self.disarmed {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.sweeping = false;
        }
    }
}

/// Filesystem-indexed store for `/v1/videos` jobs and MP4 artifacts.
///
/// Completed MP4s and metadata live exclusively on disk (`<dir>/<id>.mp4` and `<dir>/<id>.json`).
/// In-memory state holds only actively queued or running jobs for live progress and cancellation.
pub(super) struct VideoStore {
    dir: PathBuf,
    max_bytes: u64,
    ttl: Duration,
    active: Mutex<HashMap<String, ActiveVideoJob>>,
    sweep_state: Mutex<SweepState>,
    tmp_nonce: AtomicU64,
}

impl VideoStore {
    pub(super) fn open(dir: PathBuf) -> Result<Self> {
        Self::open_with_limits(dir, DEFAULT_VIDEO_MAX_BYTES, DEFAULT_VIDEO_TTL)
    }

    fn open_with_limits(dir: PathBuf, max_bytes: u64, ttl: Duration) -> Result<Self> {
        fs::create_dir_all(&dir).map_err(|e| {
            Error::execution(
                ExecutionError::State,
                format!("failed to create video store directory {}: {e}", dir.display()),
            )
        })?;
        let store = Self {
            dir,
            max_bytes,
            ttl,
            active: Mutex::new(HashMap::new()),
            sweep_state: Mutex::new(SweepState::default()),
            tmp_nonce: AtomicU64::new(1),
        };
        store.recover_on_startup();
        store.sweep();
        Ok(store)
    }

    fn json_path(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}.json"))
    }

    fn mp4_path(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}.mp4"))
    }

    fn write_atomic(&self, final_path: &Path, bytes: &[u8]) -> std::io::Result<()> {
        let nonce = self.tmp_nonce.fetch_add(1, Ordering::Relaxed);
        let file_name = final_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("video");
        let tmp_path = self.dir.join(format!("{file_name}.tmp.{nonce}"));
        let write_result = (|| -> std::io::Result<()> {
            let mut file = fs::File::create(&tmp_path)?;
            file.write_all(bytes)?;
            file.sync_data()?;
            fs::rename(&tmp_path, final_path)?;
            Ok(())
        })();
        if write_result.is_err() {
            let _ = fs::remove_file(&tmp_path);
        }
        write_result
    }

    fn write_record(&self, record: &VideoJobRecord) -> std::io::Result<usize> {
        let bytes = serde_json::to_vec_pretty(record)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        self.write_atomic(&self.json_path(&record.id), &bytes)?;
        Ok(bytes.len())
    }

    fn read_record_from_disk(&self, id: &str) -> Option<VideoJobRecord> {
        let bytes = fs::read(self.json_path(id)).ok()?;
        serde_json::from_slice(&bytes).ok()
    }

    fn recover_on_startup(&self) {
        let Ok(entries) = fs::read_dir(&self.dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if name.contains(".tmp.") {
                let _ = fs::remove_file(&path);
                continue;
            }
            if !name.ends_with(".json") {
                continue;
            }
            let Ok(bytes) = fs::read(&path) else {
                continue;
            };
            let Ok(mut record) = serde_json::from_slice::<VideoJobRecord>(&bytes) else {
                continue;
            };
            if matches!(
                record.status,
                VideoJobStatus::Queued | VideoJobStatus::InProgress
            ) {
                record.status = VideoJobStatus::Failed;
                record.error = Some(VideoJobError {
                    code: "server_restarted".to_owned(),
                    message: "server restarted before video generation completed".to_owned(),
                });
                let _ = fs::remove_file(self.mp4_path(&record.id));
                let _ = self.write_record(&record);
            } else if record.status == VideoJobStatus::Failed {
                let _ = fs::remove_file(self.mp4_path(&record.id));
            }
        }
    }

    fn register_active(
        &self,
        record: VideoJobRecord,
        cancel_flag: Arc<AtomicBool>,
        cancel_notify: Arc<tokio::sync::Notify>,
    ) -> std::io::Result<Arc<AtomicBool>> {
        let deleted = Arc::new(AtomicBool::new(false));
        self.write_record(&record)?;
        self.active.lock().unwrap_or_else(|e| e.into_inner()).insert(
            record.id.clone(),
            ActiveVideoJob {
                record,
                cancel_flag,
                cancel_notify,
                deleted: deleted.clone(),
            },
        );
        Ok(deleted)
    }

    fn update_progress(&self, id: &str, step: u32, total_steps: u32) {
        let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(job) = active.get_mut(id) {
            job.record.status = VideoJobStatus::InProgress;
            let pct = if total_steps > 0 {
                ((u64::from(step) * 99) / u64::from(total_steps)).min(99) as u8
            } else {
                0
            };
            job.record.progress = job.record.progress.max(pct);
        }
    }

    fn complete_job(&self, id: &str, mp4_bytes: &[u8], deleted: &AtomicBool) {
        if deleted.load(Ordering::Acquire) {
            return;
        }
        let Some(mut record) = ({
            let active = self.active.lock().unwrap_or_else(|e| e.into_inner());
            active.get(id).map(|j| j.record.clone())
        }) else {
            return;
        };

        if let Err(err) = self.write_atomic(&self.mp4_path(id), mp4_bytes) {
            self.fail_job(
                id,
                "storage_error",
                format!("failed to write video file: {err}"),
                deleted,
            );
            return;
        }

        if deleted.load(Ordering::Acquire) {
            let _ = fs::remove_file(self.mp4_path(id));
            return;
        }

        record.status = VideoJobStatus::Completed;
        record.progress = 100;
        record.completed_at = Some(images::unix_timestamp_secs());
        record.error = None;
        let json_bytes = match self.write_record(&record) {
            Ok(n) => n,
            Err(err) => {
                let _ = fs::remove_file(self.mp4_path(id));
                self.fail_job(
                    id,
                    "storage_error",
                    format!("failed to write video metadata: {err}"),
                    deleted,
                );
                return;
            }
        };

        let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        active.remove(id);
        drop(active);

        if deleted.load(Ordering::Acquire) {
            let _ = fs::remove_file(self.mp4_path(id));
            let _ = fs::remove_file(self.json_path(id));
        } else {
            self.record_written_bytes(mp4_bytes.len() as u64 + json_bytes as u64);
            self.maybe_sweep();
        }
    }

    fn fail_job(&self, id: &str, code: &str, message: String, deleted: &AtomicBool) {
        if deleted.load(Ordering::Acquire) {
            let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
            active.remove(id);
            drop(active);
            let _ = fs::remove_file(self.mp4_path(id));
            let _ = fs::remove_file(self.json_path(id));
            return;
        }
        let Some(mut record) = ({
            let active = self.active.lock().unwrap_or_else(|e| e.into_inner());
            active.get(id).map(|j| j.record.clone())
        }) else {
            return;
        };

        record.status = VideoJobStatus::Failed;
        record.error = Some(VideoJobError {
            code: code.to_owned(),
            message,
        });
        let json_bytes = self.write_record(&record).ok();

        let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        active.remove(id);
        drop(active);

        if deleted.load(Ordering::Acquire) {
            let _ = fs::remove_file(self.mp4_path(id));
            let _ = fs::remove_file(self.json_path(id));
        } else if let Some(n) = json_bytes {
            self.record_written_bytes(n as u64);
            self.maybe_sweep();
        }
    }

    pub(super) fn get(&self, id: &str) -> Option<VideoJobRecord> {
        if !is_valid_video_id(id) {
            return None;
        }
        if let Some(job) = self
            .active
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(id)
        {
            return Some(job.record.clone());
        }
        self.read_record_from_disk(id)
    }

    pub(super) fn list(&self) -> Vec<VideoJobRecord> {
        let mut by_id: HashMap<String, VideoJobRecord> = HashMap::new();
        if let Ok(entries) = fs::read_dir(&self.dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                if !name.ends_with(".json") || name.contains(".tmp.") {
                    continue;
                }
                if let Ok(bytes) = fs::read(&path)
                    && let Ok(record) = serde_json::from_slice::<VideoJobRecord>(&bytes)
                {
                    by_id.insert(record.id.clone(), record);
                }
            }
        }
        for (id, job) in self.active.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            by_id.insert(id.clone(), job.record.clone());
        }
        let mut items: Vec<VideoJobRecord> = by_id.into_values().collect();
        items.sort_by(|a, b| b.created_at.cmp(&a.created_at).then_with(|| b.id.cmp(&a.id)));
        items
    }

    pub(super) fn delete(&self, id: &str) -> bool {
        if !is_valid_video_id(id) {
            return false;
        }
        let active_removed = {
            let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(job) = active.remove(id) {
                job.deleted.store(true, Ordering::Release);
                job.cancel_flag.store(true, Ordering::Release);
                // `drive_video_job` is the sole waiter; `notify_one()` stores a permit so
                // a cancellation racing before the waiter's first `notified().await` poll
                // cannot be lost.
                job.cancel_notify.notify_one();
                true
            } else {
                false
            }
        };
        let mp4_removed = fs::remove_file(self.mp4_path(id)).is_ok();
        let json_removed = fs::remove_file(self.json_path(id)).is_ok();
        active_removed || mp4_removed || json_removed
    }

    fn record_written_bytes(&self, bytes: u64) {
        let mut state = self.sweep_state.lock().unwrap_or_else(|e| e.into_inner());
        state.tracked_bytes = state.tracked_bytes.saturating_add(bytes);
        if state.sweeping {
            state.added_during_sweep = state.added_during_sweep.saturating_add(bytes);
        }
    }

    fn maybe_sweep(&self) {
        {
            let mut state = self.sweep_state.lock().unwrap_or_else(|e| e.into_inner());
            if state.sweeping {
                return;
            }
            let over_budget = self.max_bytes > 0 && state.tracked_bytes > self.max_bytes;
            let ttl_due = self.ttl > Duration::ZERO
                && state
                    .last_sweep
                    .is_none_or(|t| t.elapsed() >= VIDEO_SWEEP_INTERVAL.min(self.ttl));
            if !over_budget && !ttl_due {
                return;
            }
            state.sweeping = true;
            state.added_during_sweep = 0;
        }
        self.run_sweep_locked();
    }

    pub(super) fn sweep(&self) {
        {
            let mut state = self.sweep_state.lock().unwrap_or_else(|e| e.into_inner());
            if state.sweeping {
                return;
            }
            state.sweeping = true;
            state.added_during_sweep = 0;
        }
        self.run_sweep_locked();
    }

    fn run_sweep_locked(&self) {
        let mut guard = SweepGuard {
            state: &self.sweep_state,
            disarmed: false,
        };
        loop {
            let active_ids: std::collections::HashSet<String> = self
                .active
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .keys()
                .cloned()
                .collect();

            let now = SystemTime::now();
            let mut entries: Vec<(String, u64, SystemTime)> = Vec::new();
            let mut seen_json: std::collections::HashSet<String> = std::collections::HashSet::new();
            let mut mp4_ids: Vec<String> = Vec::new();
            let Ok(read_dir) = fs::read_dir(&self.dir) else {
                return;
            };
            for entry in read_dir.flatten() {
                let path = entry.path();
                let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                if name.contains(".tmp.") {
                    continue;
                }
                if let Some(id) = name.strip_suffix(".mp4") {
                    if !active_ids.contains(id) {
                        mp4_ids.push(id.to_owned());
                    }
                    continue;
                }
                let Some(id) = name.strip_suffix(".json") else {
                    continue;
                };
                if active_ids.contains(id) {
                    continue;
                }
                seen_json.insert(id.to_owned());
                let json_meta = fs::metadata(&path).ok();
                let mp4_path = self.mp4_path(id);
                let mp4_meta = fs::metadata(&mp4_path).ok();
                let mtime = mp4_meta
                    .as_ref()
                    .and_then(|m| m.modified().ok())
                    .or_else(|| json_meta.as_ref().and_then(|m| m.modified().ok()))
                    .unwrap_or(UNIX_EPOCH);

                let expired = self.ttl > Duration::ZERO
                    && now
                        .duration_since(mtime)
                        .is_ok_and(|age| age > self.ttl);
                if expired {
                    let _ = fs::remove_file(&mp4_path);
                    let _ = fs::remove_file(&path);
                    continue;
                }

                let size = json_meta.map_or(0, |m| m.len()) + mp4_meta.map_or(0, |m| m.len());
                entries.push((id.to_owned(), size, mtime));
            }
            // Remove orphaned `.mp4` files that lack a `.json` index and are not active.
            for id in mp4_ids {
                if !seen_json.contains(&id) {
                    let _ = fs::remove_file(self.mp4_path(&id));
                }
            }

            let mut total_bytes: u64 = entries.iter().map(|(_, sz, _)| *sz).sum();
            if self.max_bytes > 0 && total_bytes > self.max_bytes {
                // Evict oldest artifacts first until total size fits under max_bytes.
                entries.sort_by_key(|(_, _, mtime)| *mtime);
                for (id, size, _) in entries {
                    if total_bytes <= self.max_bytes {
                        break;
                    }
                    let _ = fs::remove_file(self.mp4_path(&id));
                    let _ = fs::remove_file(self.json_path(&id));
                    total_bytes = total_bytes.saturating_sub(size);
                }
            }

            let mut state = self.sweep_state.lock().unwrap_or_else(|e| e.into_inner());
            #[cfg(test)]
            {
                state.sweep_count += 1;
            }
            let added = state.added_during_sweep;
            state.added_during_sweep = 0;
            state.tracked_bytes = total_bytes.saturating_add(added);
            state.last_sweep = Some(Instant::now());
            if added > 0 && self.max_bytes > 0 && state.tracked_bytes > self.max_bytes {
                continue;
            }
            state.sweeping = false;
            guard.disarmed = true;
            break;
        }
    }
}

pub(super) fn is_valid_video_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

pub(super) fn format_video_seconds(frames: u32, fps: u32) -> String {
    if fps == 0 {
        return "0".to_owned();
    }
    if frames.is_multiple_of(fps) {
        return (frames / fps).to_string();
    }
    let s = format!("{:.2}", f64::from(frames) / f64::from(fps));
    s.trim_end_matches('0').trim_end_matches('.').to_owned()
}

fn parse_size_pair(raw: &str) -> Result<Option<(u32, u32)>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    let Some((w_str, h_str)) = trimmed.split_once('x').or_else(|| trimmed.split_once('X')) else {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!("invalid size '{trimmed}'; expected 'WxH' or 'auto'"),
        ));
    };
    let width: u32 = w_str.parse().map_err(|_| {
        Error::admission(
            AdmissionError::Invalid,
            format!("invalid size width in '{trimmed}'"),
        )
    })?;
    let height: u32 = h_str.parse().map_err(|_| {
        Error::admission(
            AdmissionError::Invalid,
            format!("invalid size height in '{trimmed}'"),
        )
    })?;
    if width == 0 || height == 0 {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "size width and height must be positive",
        ));
    }
    Ok(Some((width, height)))
}

fn parse_optional_seconds(value: Option<&Value>) -> Result<Option<f64>> {
    let Some(v) = value else {
        return Ok(None);
    };
    if v.is_null() {
        return Ok(None);
    }
    let parsed = match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
                return Ok(None);
            }
            trimmed.parse::<f64>().ok()
        }
        _ => None,
    };
    let Some(secs) = parsed.filter(|s| s.is_finite() && *s > 0.0) else {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "seconds must be a positive number or numeric string",
        ));
    };
    Ok(Some(secs))
}

fn parse_optional_fps(value: Option<&Value>) -> Result<Option<f64>> {
    let Some(v) = value else {
        return Ok(None);
    };
    if v.is_null() {
        return Ok(None);
    }
    let parsed = match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
                return Ok(None);
            }
            trimmed.parse::<f64>().ok()
        }
        _ => None,
    };
    let Some(fps) = parsed.filter(|f| f.is_finite() && *f > 0.0) else {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "fps must be a positive number or numeric string",
        ));
    };
    Ok(Some(fps))
}

fn parse_optional_scale(value: Option<&Value>, field_name: &str) -> Result<f32> {
    let Some(v) = value else {
        return Ok(1.0);
    };
    if v.is_null() {
        return Ok(1.0);
    }
    let parsed = match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
                return Ok(1.0);
            }
            trimmed.parse::<f64>().ok()
        }
        _ => None,
    };
    let Some(scale) = parsed.filter(|s| s.is_finite() && (0.25..=1.0).contains(s)) else {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!("{field_name} must be a number between 0.25 and 1.0"),
        ));
    };
    Ok(scale as f32)
}

/// Snap optional `(width, height)`, `seconds`, and `fps` to the nearest prepared `VideoOutputVariant`.
pub(super) fn resolve_video_variant(
    capabilities: &CoreCapabilities,
    requested_size: Option<(u32, u32)>,
    requested_seconds: Option<f64>,
    requested_fps: Option<f64>,
) -> Result<(usize, &VideoOutputVariant)> {
    if capabilities.video_outputs.is_empty() {
        return Err(Error::admission(
            AdmissionError::Feature,
            "loaded model core does not support video generation",
        ));
    }
    let default_idx = capabilities
        .default_video_output_index()
        .unwrap_or(0);
    if requested_size.is_none() && requested_seconds.is_none() && requested_fps.is_none() {
        return Ok((default_idx, &capabilities.video_outputs[default_idx]));
    }

    let default_var = &capabilities.video_outputs[default_idx];
    let default_encode_fps = crate::model::video_encode_fps(default_var.fps);
    let default_logical_fps = crate::model::video_logical_fps(default_var.fps);
    let (target_w, target_h) = requested_size.unwrap_or((default_var.width, default_var.height));
    let target_secs = requested_seconds
        .unwrap_or_else(|| f64::from(default_var.frames) / f64::from(default_encode_fps));
    let target_fps = requested_fps.unwrap_or(default_logical_fps);

    let req_log_aspect = (f64::from(target_w) / f64::from(target_h)).ln();
    let req_log_scale = 0.5 * (f64::from(target_w) * f64::from(target_h)).ln();
    let req_log_dur = target_secs.ln();
    let req_log_fps = target_fps.ln();

    let mut best_idx = default_idx;
    let mut best_score = f64::INFINITY;
    for (idx, cand) in capabilities.video_outputs.iter().enumerate() {
        let cand_encode_fps = crate::model::video_encode_fps(cand.fps);
        let cand_logical_fps = crate::model::video_logical_fps(cand.fps);
        let cand_log_aspect = (f64::from(cand.width) / f64::from(cand.height)).ln();
        let cand_log_scale = 0.5 * (f64::from(cand.width) * f64::from(cand.height)).ln();
        let cand_log_dur = (f64::from(cand.frames) / f64::from(cand_encode_fps)).ln();
        let cand_log_fps = cand_logical_fps.ln();
        let score = SIZE_ASPECT_WEIGHT * (cand_log_aspect - req_log_aspect).abs()
            + SIZE_SCALE_WEIGHT * (cand_log_scale - req_log_scale).abs()
            + DURATION_WEIGHT * (cand_log_dur - req_log_dur).abs()
            + FPS_WEIGHT * (cand_log_fps - req_log_fps).abs();
        let better = if (score - best_score).abs() <= 1e-12 {
            let best = &capabilities.video_outputs[best_idx];
            let cand_area = u64::from(cand.width) * u64::from(cand.height);
            let best_area = u64::from(best.width) * u64::from(best.height);
            (cand.default_variant, cand_area, cand.frames)
                > (best.default_variant, best_area, best.frames)
        } else {
            score < best_score
        };
        if better {
            best_idx = idx;
            best_score = score;
        }
    }
    Ok((best_idx, &capabilities.video_outputs[best_idx]))
}

/// Maximum total Wan2.2 VAE reference latent tokens supported by the 60s Tier-2 denoise graph
/// (`344,064` tokens = 60s @ 12.5 fps x 896x512 = 192 x 56 x 32).
const MAX_VIDEO_REF_VAE_TOKENS: usize = 344_064;
const REF_TIER_BASE: usize = 8_192;
/// Upstream MAGI-2 dual-FPS reference video sampling: 2.0 fps for Qwen3.5 ViT, 12.5 fps for Wan2.2 VAE.
const QWEN_VIDEO_VIT_FPS: f32 = 2.0;
const QWEN_VIDEO_VIT_MAX_FRAMES: usize = 120;
const WAN_VIDEO_VAE_FPS: f32 = 12.5;
const WAN_VIDEO_VAE_MAX_FRAMES: usize = 750;
/// Maximum spatial side for any single reference image fed into `vision_p4096` (`1280x1280` canvas).
const MAX_VIDEO_REF_IMAGE_SIDE: usize = 1280;

enum RawReferenceMedia {
    Image(images::RawImagePayload),
    Video(Vec<u8>),
}

#[derive(Default)]
struct MultipartVideoMedia {
    references: Vec<RawReferenceMedia>,
    first_frame: Option<images::RawImagePayload>,
}

fn sniff_mp4_bytes(bytes: &[u8], content_type: Option<&str>) -> bool {
    if bytes.len() >= 12 && &bytes[4..8] == b"ftyp" {
        return true;
    }
    content_type.is_some_and(|ct| {
        let mime = ct
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        matches!(mime.as_str(), "video/mp4" | "video/quicktime")
    })
}

fn decode_base64_media_string(
    raw: &str,
    max_encoded_bytes: usize,
) -> Result<(Vec<u8>, Option<String>)> {
    use base64::Engine as _;

    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(Error::admission(
            AdmissionError::Image,
            "input media string must be nonempty",
        ));
    }
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        return Err(Error::admission(
            AdmissionError::Image,
            "remote media URLs are not supported; provide base64 bytes or a base64 data URL",
        ));
    }
    let (data, content_type) = if let Some(rest) = trimmed.strip_prefix("data:") {
        let Some((meta, payload)) = rest.split_once(',') else {
            return Err(Error::admission(
                AdmissionError::Image,
                "invalid media data URL; expected data:<mime>;base64,<data>",
            ));
        };
        let Some(mime) = meta.strip_suffix(";base64") else {
            return Err(Error::admission(
                AdmissionError::Image,
                "media data URL must use base64 encoding",
            ));
        };
        (payload.trim(), Some(mime.trim().to_ascii_lowercase()))
    } else {
        (trimmed, None)
    };
    if data.len() > max_encoded_bytes.div_ceil(3).saturating_mul(4) {
        return Err(Error::admission(
            AdmissionError::Image,
            "encoded media exceeds the configured byte limit",
        ));
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(data)
        .map_err(|error| {
            Error::admission(
                AdmissionError::Image,
                format!("invalid media base64: {error}"),
            )
        })?;
    if bytes.is_empty() {
        return Err(Error::admission(
            AdmissionError::Image,
            "input media payload is empty",
        ));
    }
    if bytes.len() > max_encoded_bytes {
        return Err(Error::admission(
            AdmissionError::Image,
            "encoded media exceeds the configured byte limit",
        ));
    }
    Ok((bytes, content_type))
}

fn parse_json_reference_entry(
    value: &Value,
    max_encoded_bytes: usize,
    force_video: bool,
    force_image: bool,
) -> Result<RawReferenceMedia> {
    let raw_str = match value {
        Value::String(s) => s.as_str(),
        Value::Object(obj) => {
            if let Some(v) = obj.get("video_url").or_else(|| obj.get("image_url")) {
                match v {
                    Value::String(s) => s.as_str(),
                    Value::Object(inner) => inner.get("url").and_then(Value::as_str).ok_or_else(|| {
                        Error::admission(
                            AdmissionError::Invalid,
                            "media URL object requires a string 'url' field",
                        )
                    })?,
                    _ => {
                        return Err(Error::admission(
                            AdmissionError::Invalid,
                            "media URL field must be a string or object with a string 'url' field",
                        ));
                    }
                }
            } else if let Some(b64) = obj.get("b64_json").and_then(Value::as_str) {
                b64
            } else {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "media object requires an 'image_url', 'video_url', or 'b64_json' field",
                ));
            }
        }
        _ => {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "reference media entry must be a base64 string, data URL, or object",
            ));
        }
    };
    let (bytes, content_type) = decode_base64_media_string(raw_str, max_encoded_bytes)?;
    let is_video = sniff_mp4_bytes(&bytes, content_type.as_deref());
    let is_image = images::sniff_image_encoding(&bytes, content_type.as_deref()).is_some();
    if force_video {
        if !is_video {
            return Err(Error::admission(
                AdmissionError::Image,
                "unsupported video reference format; expected H.264 MP4",
            ));
        }
        return Ok(RawReferenceMedia::Video(bytes));
    }
    if force_image {
        if !is_image {
            return Err(Error::admission(
                AdmissionError::Image,
                "unsupported image reference format; expected PNG, JPEG, WebP, or GIF",
            ));
        }
        return Ok(RawReferenceMedia::Image(images::RawImagePayload {
            bytes,
            content_type,
        }));
    }
    if is_video {
        Ok(RawReferenceMedia::Video(bytes))
    } else if is_image {
        Ok(RawReferenceMedia::Image(images::RawImagePayload {
            bytes,
            content_type,
        }))
    } else {
        Err(Error::admission(
            AdmissionError::Image,
            "unsupported input_reference format; expected PNG, JPEG, WebP, GIF, or H.264 MP4",
        ))
    }
}

fn push_json_media_field(
    out: &mut Vec<RawReferenceMedia>,
    val: &Value,
    max_encoded_bytes: usize,
    force_video: bool,
    force_image: bool,
) -> Result<()> {
    match val {
        Value::Null => Ok(()),
        Value::Array(items) => {
            for item in items {
                if !item.is_null() {
                    out.push(parse_json_reference_entry(
                        item,
                        max_encoded_bytes,
                        force_video,
                        force_image,
                    )?);
                }
            }
            Ok(())
        }
        single => {
            out.push(parse_json_reference_entry(
                single,
                max_encoded_bytes,
                force_video,
                force_image,
            )?);
            Ok(())
        }
    }
}

fn pad_rgb_edge_to_multiple_32(image: &RgbImage) -> Result<RgbImage> {
    let w = image.width();
    let h = image.height();
    let pw = w.div_ceil(32) * 32;
    let ph = h.div_ceil(32) * 32;
    if pw == w && ph == h {
        return Ok(image.clone());
    }
    let src = image.pixels();
    let mut dst = vec![0u8; pw * ph * 3];
    for y in 0..ph {
        let sy = y.min(h - 1);
        for x in 0..pw {
            let sx = x.min(w - 1);
            let s_off = (sy * w + sx) * 3;
            let d_off = (y * pw + x) * 3;
            dst[d_off..d_off + 3].copy_from_slice(&src[s_off..s_off + 3]);
        }
    }
    RgbImage::new(pw, ph, dst)
}

fn fit_reference_images_to_budget(
    processor: &crate::frontend::images::ImageProcessor,
    raw_images: &[RgbImage],
    max_patch_cap: usize,
    max_side: usize,
    image_scale: f32,
    available_vit_tokens: usize,
    available_vae_tokens: usize,
    max_prompt_tokens: usize,
) -> Result<Vec<RgbImage>> {
    if raw_images.is_empty() {
        return Ok(Vec::new());
    }
    let user_scale = f64::from(image_scale.clamp(0.25, 1.0));
    // Apply optional user `image_scale` (< 1.0) and clamp every image so its longer side <= `max_side`.
    let clamped: Vec<RgbImage> = raw_images
        .iter()
        .map(|img| {
            let w = img.width();
            let h = img.height();
            let longest = w.max(h);
            let side_scale = if longest > max_side {
                max_side as f64 / longest as f64
            } else {
                1.0
            };
            let scale = (user_scale * side_scale).min(side_scale);
            if (scale - 1.0).abs() <= 1e-6 {
                Ok(img.clone())
            } else {
                let nw = ((w as f64 * scale).floor() as usize).max(32);
                let nh = ((h as f64 * scale).floor() as usize).max(32);
                crate::frontend::images::resize_bicubic(img, nw, nh)
                    .map_err(|error| error.admission_context(AdmissionError::Image))
            }
        })
        .collect::<Result<Vec<_>>>()?;

    // Each Qwen 16x16 image patch == 1 Wan2.2 VAE latent token, and 4 patches == 1 merged ViT token.
    // Combining both budgets into a single ViT token cap guarantees BOTH fit simultaneously for ANY count N!
    let effective_vit_budget = available_vit_tokens.min(available_vae_tokens / 4);
    images::fit_images_to_diffusion_budget(
        processor,
        &clamped,
        max_patch_cap,
        effective_vit_budget,
        max_prompt_tokens,
    )
}

fn render_video_reference_prompt(
    frontend: &crate::frontend::Frontend,
    has_first_frame: bool,
    ref_is_video: &[bool],
    text: &str,
) -> Result<crate::frontend::RenderedPrompt> {
    let mut content = Vec::with_capacity(ref_is_video.len() * 3 + 5);
    let mut img_url_idx = 0usize;
    let mut vid_url_idx = 0usize;
    if has_first_frame {
        content.push(json!({ "type": "text", "text": "first_frame: " }));
        content.push(json!({
            "type": "image_url",
            "image_url": { "url": format!("image://{img_url_idx}") }
        }));
        content.push(json!({ "type": "text", "text": "\n" }));
        img_url_idx += 1;
    }
    let mut fig_num = 0usize;
    let mut vid_num = 0usize;
    for (slot_zero, &is_video) in ref_is_video.iter().enumerate() {
        let slot = slot_zero + 1;
        if is_video {
            vid_num += 1;
            content.push(json!({
                "type": "text",
                "text": format!("ref_{slot} / video_{vid_num}: ")
            }));
            content.push(json!({
                "type": "video_url",
                "video_url": { "url": format!("video://{vid_url_idx}") }
            }));
            content.push(json!({ "type": "text", "text": "\n" }));
            vid_url_idx += 1;
        } else {
            fig_num += 1;
            content.push(json!({
                "type": "text",
                "text": format!("ref_{slot} / figure_{fig_num}: ")
            }));
            content.push(json!({
                "type": "image_url",
                "image_url": { "url": format!("image://{img_url_idx}") }
            }));
            content.push(json!({ "type": "text", "text": "\n" }));
            img_url_idx += 1;
        }
    }
    content.push(json!({
        "type": "text",
        "text": format!("User Prompt:\n{text}")
    }));
    let messages = [json!({
        "role": "user",
        "content": content
    })];
    let mut options = Map::new();
    options.insert("add_generation_prompt".into(), Value::Bool(false));
    frontend.render_chat(&messages, &options)
}

struct DecodedVideoRequest {
    model: Option<String>,
    prompt: String,
    requested_size: Option<(u32, u32)>,
    requested_seconds: Option<f64>,
    requested_fps: Option<f64>,
    video_scale: f32,
    image_scale: f32,
    total_steps: u32,
    seed: u64,
    core_parameters: CoreParameters,
    first_frame: Option<images::RawImagePayload>,
    references: Vec<RawReferenceMedia>,
}

fn resolve_video_core_parameters(
    contract: &crate::model::PreparedContract,
    object: &Map<String, Value>,
) -> Result<CoreParameters> {
    let preset = match object.get("sparse_attn") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => {
            let trimmed = s.trim().to_ascii_lowercase();
            if trimmed.is_empty() {
                None
            } else {
                let values = match trimmed.as_str() {
                    "off" | "dense" | "none" => (0.0f64, 0.0f64, 1.0f64),
                    "quality" => (0.90f64, 0.40f64, 0.31f64),
                    "balanced" => (1.40f64, 0.60f64, 0.12f64),
                    "fast" => (1.75f64, 0.75f64, 0.06f64),
                    _ => {
                        return Err(Error::admission(
                            AdmissionError::Invalid,
                            format!(
                                "unsupported sparse_attn preset '{s}'; expected 'off', 'quality', 'balanced', or 'fast'"
                            ),
                        ));
                    }
                };
                Some((trimmed, values))
            }
        }
        Some(_) => {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "sparse_attn must be a string ('off', 'quality', 'balanced', or 'fast')",
            ));
        }
    };

    let Some((preset_name, (tau, tau_min, start_pct))) = preset else {
        return images::resolve_diffusion_core_parameters(contract, object);
    };

    let supports_sparse = contract.core_parameter("sparse_tau").is_some()
        && contract.core_parameter("sparse_tau_min").is_some()
        && contract.core_parameter("sparse_start_percent").is_some();
    if !supports_sparse {
        if matches!(preset_name.as_str(), "off" | "dense" | "none") {
            return images::resolve_diffusion_core_parameters(contract, object);
        }
        return Err(Error::admission(
            AdmissionError::Feature,
            "sparse_attn is not supported by this model core",
        ));
    }

    let mut merged = object.clone();
    let explicit_cp = object.get("core_parameters").and_then(Value::as_object);
    for (name, val) in [
        ("sparse_tau", tau),
        ("sparse_tau_min", tau_min),
        ("sparse_start_percent", start_pct),
    ] {
        let has_top = object.get(name).is_some_and(|v| !v.is_null());
        let has_cp = explicit_cp
            .and_then(|m| m.get(name))
            .is_some_and(|v| !v.is_null());
        if !has_top && !has_cp {
            merged.insert(name.to_owned(), serde_json::json!(val));
        }
    }
    images::resolve_diffusion_core_parameters(contract, &merged)
}

fn decode_video_object(
    state: &HttpState,
    catalog: &DiffusionCatalog,
    object: &Map<String, Value>,
    multipart_media: MultipartVideoMedia,
) -> Result<DecodedVideoRequest> {
    for field in UNSUPPORTED_STANDARD_VIDEO_FIELDS {
        if let Some(value) = object.get(field)
            && !value.is_null()
            && !(field == "stream" && value == &Value::Bool(false))
        {
            return Err(Error::admission(
                AdmissionError::Feature,
                format!("{field} is not supported on /v1/videos"),
            ));
        }
    }

    if let Some(neg) = object.get("negative_prompt")
        && !neg.is_null()
    {
        let Some(s) = neg.as_str() else {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "negative_prompt must be a string",
            ));
        };
        if !s.is_empty() {
            return Err(Error::admission(
                AdmissionError::Feature,
                "negative_prompt is unsupported; guidance is handled internally by the prepared core",
            ));
        }
    }

    let model = match object.get("model") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "model must be a string",
            ));
        }
    };

    let prompt = match object.get("prompt") {
        Some(Value::String(s)) if !s.trim().is_empty() => s.clone(),
        _ => {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "prompt must be a nonempty string",
            ));
        }
    };

    let requested_size = match object.get("size") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => parse_size_pair(s)?,
        Some(_) => {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "size must be a string",
            ));
        }
    };

    let requested_seconds = parse_optional_seconds(object.get("seconds"))?;
    let requested_fps = parse_optional_fps(object.get("fps"))?;
    let video_scale = parse_optional_scale(object.get("video_scale"), "video_scale")?;
    let image_scale = parse_optional_scale(object.get("image_scale"), "image_scale")?;

    let reference_mode = match object.get("reference_mode") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => {
            let trimmed = s.trim().to_ascii_lowercase();
            if trimmed.is_empty() || trimmed == "reference" {
                None
            } else if trimmed == "first_frame" {
                Some("first_frame")
            } else {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!("unsupported reference_mode '{s}'; expected 'reference' or 'first_frame'"),
                ));
            }
        }
        Some(_) => {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "reference_mode must be a string",
            ));
        }
    };

    let total_steps = match object.get("num_inference_steps") {
        None | Some(Value::Null) => catalog.default_steps,
        Some(Value::Number(n)) => {
            let Some(steps) = n.as_u64().and_then(|v| u32::try_from(v).ok()) else {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "num_inference_steps must be a positive integer",
                ));
            };
            if steps < catalog.min_steps || steps > catalog.max_steps {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!(
                        "num_inference_steps {} is outside prepared range {}..={}",
                        steps, catalog.min_steps, catalog.max_steps
                    ),
                ));
            }
            steps
        }
        Some(_) => {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "num_inference_steps must be an integer",
            ));
        }
    };

    let seed = match object.get("seed") {
        None | Some(Value::Null) => images::os_random_seed(),
        Some(Value::Number(n)) => n.as_u64().ok_or_else(|| {
            Error::admission(AdmissionError::Invalid, "seed must be an unsigned integer")
        })?,
        Some(_) => {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "seed must be an integer",
            ));
        }
    };

    let core_parameters =
        resolve_video_core_parameters(&state.runtime.config().contract, object)?;

    let max_image_encoded_bytes = state
        .images
        .as_ref()
        .map_or(state.max_body_bytes, |img| img.limits().max_encoded_bytes);
    let max_video_encoded_bytes = state.max_body_bytes.max(max_image_encoded_bytes);

    let mut references = multipart_media.references;
    let mut first_frame = multipart_media.first_frame;

    if let Some(val) = object.get("first_frame")
        && !val.is_null()
    {
        if first_frame.is_some() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "only one first_frame image may be specified",
            ));
        }
        first_frame = Some(images::parse_json_image_entry(val, max_image_encoded_bytes)?);
    }
    if let Some(val) = object.get("input_reference") {
        push_json_media_field(&mut references, val, max_video_encoded_bytes, false, false)?;
    }
    for key in ["reference_images", "images", "image"] {
        if let Some(val) = object.get(key) {
            push_json_media_field(&mut references, val, max_image_encoded_bytes, false, true)?;
        }
    }
    for key in ["video_reference", "reference_videos", "video"] {
        if let Some(val) = object.get(key) {
            push_json_media_field(&mut references, val, max_video_encoded_bytes, true, false)?;
        }
    }

    if reference_mode == Some("first_frame")
        && first_frame.is_none()
        && references.len() == 1
        && matches!(&references[0], RawReferenceMedia::Image(_))
    {
        if let RawReferenceMedia::Image(img) = references.remove(0) {
            first_frame = Some(img);
        }
    }

    Ok(DecodedVideoRequest {
        model,
        prompt,
        requested_size,
        requested_seconds,
        requested_fps,
        video_scale,
        image_scale,
        total_steps,
        seed,
        core_parameters,
        first_frame,
        references,
    })
}

async fn parse_multipart_video_request(
    mut multipart: Multipart,
    max_body_bytes: usize,
) -> Result<(Map<String, Value>, MultipartVideoMedia)> {
    let mut object = Map::new();
    let mut media = MultipartVideoMedia::default();
    let mut total_bytes = 0usize;

    while let Some(field) = multipart.next_field().await.map_err(|e| {
        Error::admission(
            AdmissionError::Invalid,
            format!("invalid multipart form data: {e}"),
        )
    })? {
        let Some(name) = field.name().map(str::to_owned) else {
            continue;
        };
        let content_type = field.content_type().map(str::to_owned);
        let bytes = field.bytes().await.map_err(|e| {
            Error::admission(
                AdmissionError::Invalid,
                format!("failed reading multipart field '{name}': {e}"),
            )
        })?;
        total_bytes = total_bytes.saturating_add(bytes.len());
        if total_bytes > max_body_bytes {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "request body exceeds maximum allowed size",
            ));
        }

        match name.as_str() {
            "first_frame" => {
                if media.first_frame.is_some() {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        "only one first_frame image is supported",
                    ));
                }
                if bytes.is_empty() {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        "first_frame must be nonempty",
                    ));
                }
                if images::sniff_image_encoding(&bytes, content_type.as_deref()).is_none() {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        "unsupported first_frame image format; expected PNG, JPEG, WebP, or GIF",
                    ));
                }
                media.first_frame = Some(images::RawImagePayload {
                    bytes: bytes.to_vec(),
                    content_type,
                });
                continue;
            }
            "input_reference" | "input_reference[]" => {
                if bytes.is_empty() {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        "input_reference must be nonempty",
                    ));
                }
                if sniff_mp4_bytes(&bytes, content_type.as_deref()) {
                    media.references.push(RawReferenceMedia::Video(bytes.to_vec()));
                } else if images::sniff_image_encoding(&bytes, content_type.as_deref()).is_some() {
                    media.references.push(RawReferenceMedia::Image(images::RawImagePayload {
                        bytes: bytes.to_vec(),
                        content_type,
                    }));
                } else {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        "unsupported input_reference format; expected PNG, JPEG, WebP, GIF, or H.264 MP4",
                    ));
                }
                continue;
            }
            "image" | "image[]" | "reference_images" | "reference_images[]" | "images" | "images[]" => {
                if bytes.is_empty() {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!("{name} must be nonempty"),
                    ));
                }
                if images::sniff_image_encoding(&bytes, content_type.as_deref()).is_none() {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!("unsupported {name} image format; expected PNG, JPEG, WebP, or GIF"),
                    ));
                }
                media.references.push(RawReferenceMedia::Image(images::RawImagePayload {
                    bytes: bytes.to_vec(),
                    content_type,
                }));
                continue;
            }
            "video_reference"
            | "video_reference[]"
            | "reference_videos"
            | "reference_videos[]"
            | "video"
            | "video[]" => {
                if bytes.is_empty() {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!("{name} must be nonempty"),
                    ));
                }
                if !sniff_mp4_bytes(&bytes, content_type.as_deref()) {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!("unsupported {name} video format; expected H.264 MP4"),
                    ));
                }
                media.references.push(RawReferenceMedia::Video(bytes.to_vec()));
                continue;
            }
            _ => {}
        }

        let text = std::str::from_utf8(&bytes).map_err(|_| {
            Error::admission(
                AdmissionError::Invalid,
                format!("multipart field '{name}' must be valid UTF-8"),
            )
        })?;
        let val = match name.as_str() {
            "model" | "prompt" | "negative_prompt" | "size" | "seconds" | "reference_mode"
            | "sparse_attn" => {
                Value::String(text.to_owned())
            }
            "seed" | "num_inference_steps" => {
                let n: u64 = text.trim().parse().map_err(|_| {
                    Error::admission(
                        AdmissionError::Invalid,
                        format!("multipart field '{name}' must be an unsigned integer"),
                    )
                })?;
                Value::Number(n.into())
            }
            "stream" => match text.trim() {
                "true" => Value::Bool(true),
                "false" => Value::Bool(false),
                _ => Value::String(text.to_owned()),
            },
            "core_parameters" => serde_json::from_str::<Value>(text).map_err(|e| {
                Error::admission(
                    AdmissionError::Invalid,
                    format!("multipart field 'core_parameters' must be valid JSON: {e}"),
                )
            })?,
            _ => {
                if let Ok(num) = text.trim().parse::<f64>()
                    && let Some(n) = serde_json::Number::from_f64(num)
                {
                    Value::Number(n)
                } else {
                    Value::String(text.to_owned())
                }
            }
        };
        object.insert(name, val);
    }

    Ok((object, media))
}

fn check_model_name(
    state: &HttpState,
    model_catalog: &models::ModelCatalog,
    requested: Option<&str>,
) -> Result<String> {
    if let Some(name) = requested
        && !model_catalog.accepts(name)
    {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!(
                "unknown model '{name}'; loaded model is '{}'",
                state.response_model
            ),
        ));
    }
    Ok(state.response_model.clone())
}

/// Handler for `POST /v1/videos`.
pub(super) async fn create(
    State(state): State<Arc<HttpState>>,
    Extension(model_catalog): Extension<Arc<models::ModelCatalog>>,
    request: Request,
) -> Response {
    let req_id = match super::random_id_hex() {
        Ok(hex) => format!("vid_{hex}"),
        Err(message) => {
            return http::error(Protocol::Chat, StatusCode::INTERNAL_SERVER_ERROR, message);
        }
    };
    state.runtime.metrics().http_requests[super::metrics::Metrics::HTTP_REQUEST_VIDEOS]
        .fetch_add(1, Ordering::Relaxed);
    let ingress = request
        .extensions()
        .get::<Arc<OwnedSemaphorePermit>>()
        .cloned();
    let Some(ingress) = ingress else {
        return images::with_request_id(
            http::error(
                Protocol::Chat,
                StatusCode::INTERNAL_SERVER_ERROR,
                "missing ingress permit",
            ),
            &req_id,
        );
    };

    let Some(store) = state.videos.clone() else {
        return images::rejection(
            &state,
            &req_id,
            "admission",
            Error::admission(
                AdmissionError::Feature,
                "loaded model core does not support video generation",
            ),
        );
    };
    if let Err(failure) = state.supports_video_diffusion() {
        return images::rejection(&state, &req_id, "admission", failure);
    }
    let Some(catalog) = state.runtime.diffusion_catalog() else {
        return images::rejection(
            &state,
            &req_id,
            "admission",
            Error::admission(
                AdmissionError::Feature,
                "loaded model core does not expose a diffusion runtime",
            ),
        );
    };
    let catalog = catalog.clone();

    let (parts, body) = request.into_parts();
    let content_type = parts
        .headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let is_multipart = content_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .eq_ignore_ascii_case("multipart/form-data");
    let encoding = parts
        .headers
        .get(header::CONTENT_ENCODING)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let bytes = match images::read_request_body(body, state.max_body_bytes).await {
        Ok(bytes) => bytes,
        Err((status, message)) => {
            return images::with_request_id(
                http::error(Protocol::Chat, status, message),
                &req_id,
            );
        }
    };

    let parsed = if is_multipart {
        if !matches!(encoding.as_str(), "" | "identity") {
            return images::with_request_id(
                http::error(
                    Protocol::Chat,
                    StatusCode::UNSUPPORTED_MEDIA_TYPE,
                    "multipart requests require identity Content-Encoding",
                ),
                &req_id,
            );
        }
        let rebuilt = Request::from_parts(parts, Body::from(bytes));
        match <Multipart as axum::extract::FromRequest<Arc<HttpState>>>::from_request(
            rebuilt, &state,
        )
        .await
        {
            Ok(multipart) => parse_multipart_video_request(multipart, state.max_body_bytes).await,
            Err(err) => Err(Error::admission(
                AdmissionError::Invalid,
                format!("invalid multipart request: {err}"),
            )),
        }
    } else {
        let body = match http::decode_body(&bytes, &encoding, state.max_body_bytes) {
            Ok(body) => body,
            Err((status, message)) => {
                return images::with_request_id(
                    http::error(Protocol::Chat, status, message),
                    &req_id,
                );
            }
        };
        match body {
            Value::Object(map) => Ok((map, MultipartVideoMedia::default())),
            _ => Err(Error::admission(
                AdmissionError::Invalid,
                "request body must be a JSON object",
            )),
        }
    };

    let (object, multipart_media) = match parsed {
        Ok(pair) => pair,
        Err(err) => return images::rejection(&state, &req_id, "decode", err),
    };

    let decoded = match decode_video_object(&state, &catalog, &object, multipart_media) {
        Ok(d) => d,
        Err(err) => return images::rejection(&state, &req_id, "decode", err),
    };

    let model_name = match check_model_name(&state, &model_catalog, decoded.model.as_deref()) {
        Ok(m) => m,
        Err(err) => return images::rejection(&state, &req_id, "admission", err),
    };

    let Ok(frontend_permit) = state.frontend_slots.clone().acquire_owned().await else {
        return images::with_request_id(
            http::error(
                Protocol::Chat,
                StatusCode::SERVICE_UNAVAILABLE,
                "server is shutting down",
            ),
            &req_id,
        );
    };

    let frontend = state.frontend.clone();
    let image_proc = state.images.clone();
    let caps = state.capabilities.clone();
    let config = state.runtime.config().clone();
    let max_prompt_tokens = catalog
        .max_prompt_tokens()
        .min(config.limits.max_sequence_tokens);
    let image_variant_count = catalog.image_variant_count;

    let has_any_visual = decoded.first_frame.is_some() || !decoded.references.is_empty();
    let prepared = if has_any_visual {
        if !caps.image_editing {
            return images::rejection(
                &state,
                &req_id,
                "admission",
                Error::admission(
                    AdmissionError::Feature,
                    "loaded model core does not support image or video reference conditioning",
                ),
            );
        }
        let Some(image_proc) = image_proc else {
            return images::rejection(
                &state,
                &req_id,
                "admission",
                Error::admission(
                    AdmissionError::Feature,
                    "vision preprocessing is unavailable on this runtime",
                ),
            );
        };
        let has_video_refs = decoded
            .references
            .iter()
            .any(|item| matches!(item, RawReferenceMedia::Video(_)));
        if has_video_refs && !image_proc.has_video_decoder() {
            return images::rejection(
                &state,
                &req_id,
                "admission",
                Error::admission(
                    AdmissionError::Feature,
                    "loaded model core or host does not support video reference inputs",
                ),
            );
        }
        let total_media_items =
            decoded.references.len() + usize::from(decoded.first_frame.is_some());
        if let Err(error) = image_proc.check_batch(total_media_items, 0) {
            return images::rejection(
                &state,
                &req_id,
                "decode",
                error.admission_context(AdmissionError::Image),
            );
        }
        let prompt_text = decoded.prompt.clone();
        let req_size = decoded.requested_size;
        let req_secs = decoded.requested_seconds;
        let req_fps = decoded.requested_fps;
        let req_video_scale = decoded.video_scale;
        let req_image_scale = decoded.image_scale;
        let raw_first_frame = decoded.first_frame;
        let raw_references = decoded.references;
        let max_video_bytes = state.max_body_bytes;
        let catalog_for_prep = catalog.clone();
        let max_patch_cap = catalog
            .vision_graphs
            .last()
            .map(|&(_, cap)| cap)
            .or_else(|| config.contract.vision.patch_capacities.last().copied())
            .unwrap_or(0);
        let result = tokio::task::spawn_blocking(move || {
            let _permit = frontend_permit;

            let decoded_first_frame = match raw_first_frame {
                Some(ref raw) => Some(images::decode_raw_image(&image_proc, raw)?),
                None => None,
            };

            struct ProbedVideoRef {
                mp4_bytes: Arc<[u8]>,
                src_width: usize,
                src_height: usize,
                vae_chunks: usize,
                vit_chunks: usize,
            }

            enum DecodedRefItem {
                Image(RgbImage),
                Video(ProbedVideoRef),
            }

            let base_video_cfg = image_proc.video_config().unwrap_or(
                crate::frontend::images::video::VideoConfig {
                    temporal_patch_size: 2,
                    chunk_frames: 2,
                    fps: WAN_VIDEO_VAE_FPS,
                    min_frames: 2,
                    max_frames: WAN_VIDEO_VAE_MAX_FRAMES,
                    min_pixels: 16_384,
                    max_pixels: 896 * 512,
                    framing: crate::frontend::images::video::VideoFramingKind::Contiguous,
                },
            );
            let video_area_scale = f64::from(req_video_scale) * f64::from(req_video_scale);
            let scaled_video_max_pixels =
                ((base_video_cfg.max_pixels.min(896 * 512) as f64 * video_area_scale).round()
                    as usize)
                    .max(16_384);
            let vae_video_cfg = crate::frontend::images::video::VideoConfig {
                fps: WAN_VIDEO_VAE_FPS,
                min_frames: 2,
                max_frames: base_video_cfg.max_frames.max(WAN_VIDEO_VAE_MAX_FRAMES),
                min_pixels: 16_384,
                max_pixels: scaled_video_max_pixels,
                ..base_video_cfg
            };
            let vit_video_cfg = crate::frontend::images::video::VideoConfig {
                fps: QWEN_VIDEO_VIT_FPS,
                min_frames: 2,
                max_frames: QWEN_VIDEO_VIT_MAX_FRAMES,
                min_pixels: 16_384,
                max_pixels: scaled_video_max_pixels,
                ..base_video_cfg
            };

            let mut decoded_refs: Vec<DecodedRefItem> = Vec::with_capacity(raw_references.len());
            let mut ref_is_video: Vec<bool> = Vec::with_capacity(raw_references.len());
            let mut first_ref_dims: Option<(u32, u32)> = decoded_first_frame
                .as_ref()
                .map(|img| (img.width() as u32, img.height() as u32));

            for item in raw_references {
                match item {
                    RawReferenceMedia::Image(raw) => {
                        let rgb = images::decode_raw_image(&image_proc, &raw)?;
                        if first_ref_dims.is_none() {
                            first_ref_dims = Some((rgb.width() as u32, rgb.height() as u32));
                        }
                        decoded_refs.push(DecodedRefItem::Image(rgb));
                        ref_is_video.push(false);
                    }
                    RawReferenceMedia::Video(mp4_vec) => {
                        let mp4_bytes: Arc<[u8]> = Arc::from(mp4_vec);
                        let vae_probe = image_proc
                            .describe_video_mp4_with_config(
                                mp4_bytes.clone(),
                                vae_video_cfg,
                                max_video_bytes,
                                0,
                            )
                            .map_err(|error| error.admission_context(AdmissionError::Image))?;
                        let vit_probe = image_proc
                            .describe_video_mp4_with_config(
                                mp4_bytes.clone(),
                                vit_video_cfg,
                                max_video_bytes,
                                0,
                            )
                            .map_err(|error| error.admission_context(AdmissionError::Image))?;
                        if first_ref_dims.is_none() {
                            first_ref_dims = Some((
                                vae_probe.description.width as u32,
                                vae_probe.description.height as u32,
                            ));
                        }
                        let vae_chunks =
                            usize::try_from(vae_probe.description.geometry.grid_thw[0])
                                .unwrap_or(1)
                                .max(1);
                        let vit_chunks =
                            usize::try_from(vit_probe.description.geometry.grid_thw[0])
                                .unwrap_or(1)
                                .max(1);
                        decoded_refs.push(DecodedRefItem::Video(ProbedVideoRef {
                            mp4_bytes,
                            src_width: vae_probe.description.width,
                            src_height: vae_probe.description.height,
                            vae_chunks,
                            vit_chunks,
                        }));
                        ref_is_video.push(true);
                    }
                }
            }

            let target_size = req_size.or(first_ref_dims);
            let (v_idx, variant) = resolve_video_variant(&caps, target_size, req_secs, req_fps)?;

            // Resolve the active output bucket's exact maximum reference VAE latent budget.
            let bucket_tokens = catalog_for_prep
                .resolution(image_variant_count + v_idx)
                .map_or(0usize, |r| r.patch_tokens as usize);
            let is_half_fps = variant.fps == 12_500;
            let univ_t0p5: u32 = if is_half_fps { 500_012 } else { 500_025 };
            let univ_t1: u32 = if is_half_fps { 1_000_012 } else { 1_000_025 };
            let univ_t2: u32 = if is_half_fps { 2_000_012 } else { 2_000_025 };
            let has_tier0p5 = catalog_for_prep
                .denoise_graphs_for_profile(univ_t0p5)
                .next()
                .is_some();
            let has_tier1 = catalog_for_prep
                .denoise_graphs_for_profile(univ_t1)
                .next()
                .is_some();
            let has_tier2 = catalog_for_prep
                .denoise_graphs_for_profile(univ_t2)
                .next()
                .is_some();
            let tier2_v_ref_end = 443_648usize;
            let tier1_v_ref_end = 179_456usize;
            let tier0p5_v_ref_end = 60_672usize;
            let variant_ref_max = if has_tier2 {
                MAX_VIDEO_REF_VAE_TOKENS
                    .min(tier2_v_ref_end.saturating_sub(bucket_tokens))
                    .max(REF_TIER_BASE)
            } else if has_tier1 {
                MAX_VIDEO_REF_VAE_TOKENS
                    .min(tier1_v_ref_end.saturating_sub(bucket_tokens))
                    .max(REF_TIER_BASE)
            } else if has_tier0p5 {
                MAX_VIDEO_REF_VAE_TOKENS
                    .min(tier0p5_v_ref_end.saturating_sub(bucket_tokens))
            } else {
                REF_TIER_BASE
            };

            // Resize first_frame to exact target output resolution, edge-padding to a multiple of 32
            // when needed (e.g. 1280x720 -> 1280x736) so Qwen3.5 2x2 merge & Wan2.2 VAE stay exact.
            let prepared_first_frame: Option<ImageInput> = match decoded_first_frame {
                Some(img) => {
                    let resized = crate::frontend::images::resize_bicubic(
                        &img,
                        variant.width as usize,
                        variant.height as usize,
                    )
                    .map_err(|error| error.admission_context(AdmissionError::Image))?;
                    let padded = pad_rgb_edge_to_multiple_32(&resized)
                        .map_err(|error| error.admission_context(AdmissionError::Image))?;
                    let description = image_proc
                        .describe_image(&padded)
                        .map_err(|error| error.admission_context(AdmissionError::Image))?;
                    Some(ImageInput {
                        description,
                        source: ImageSource::Decoded(Arc::new(padded)),
                    })
                }
                None => None,
            };

            let has_first_frame = prepared_first_frame.is_some();
            let rendered =
                render_video_reference_prompt(&frontend, has_first_frame, &ref_is_video, &prompt_text)
                    .map_err(|error| error.admission_context(AdmissionError::Invalid))?;

            let raw_ref_images: Vec<RgbImage> = decoded_refs
                .iter()
                .filter_map(|item| match item {
                    DecodedRefItem::Image(img) => Some(img.clone()),
                    DecodedRefItem::Video(_) => None,
                })
                .collect();

            let base_tokens = rendered.token_ids.len();
            let headroom = if max_prompt_tokens >= 256 {
                64
            } else {
                max_prompt_tokens / 8
            };
            let reserved = base_tokens.saturating_add(headroom);
            let total_vit_budget = max_prompt_tokens
                .saturating_sub(reserved)
                .min(config.contract.vision.features_per_request);
            let first_frame_vit_tokens = prepared_first_frame
                .as_ref()
                .map_or(0, |inp| inp.description.geometry.tokens);
            let remaining_vit_after_ff = total_vit_budget.saturating_sub(first_frame_vit_tokens);

            // Auto-budget ALL reference videos across BOTH decoupled streams:
            //   1. Wan2.2 VAE stream @ 12.5 fps (up to `variant_ref_max`, up to 344,064 = 60s @ 896x512)
            //   2. Qwen3.5 ViT stream @ 2.0 fps (fits cleanly inside `remaining_vit_after_ff`)
            let total_vae_lat_frames: usize = decoded_refs
                .iter()
                .filter_map(|item| match item {
                    DecodedRefItem::Video(v) => Some(1 + v.vae_chunks.saturating_sub(1) / 2),
                    DecodedRefItem::Image(_) => None,
                })
                .sum();
            let total_vit_chunks: usize = decoded_refs
                .iter()
                .filter_map(|item| match item {
                    DecodedRefItem::Video(v) => Some(v.vit_chunks),
                    DecodedRefItem::Image(_) => None,
                })
                .sum();

            let img_vae_reserve = if raw_ref_images.is_empty() {
                0
            } else {
                (raw_ref_images.len().saturating_mul(1024)).min(variant_ref_max / 4)
            };
            let video_vae_budget = variant_ref_max.saturating_sub(img_vae_reserve);
            let per_lat_vae_cap = ((2048.0 * video_area_scale).round() as usize).clamp(64, 2048);
            let per_lat_vae_patches = if total_vae_lat_frames > 0 {
                (video_vae_budget / total_vae_lat_frames).clamp(64, per_lat_vae_cap)
            } else {
                0
            };

            let img_vit_reserve = if raw_ref_images.is_empty() {
                0
            } else {
                (raw_ref_images.len().saturating_mul(256)).min(remaining_vit_after_ff / 3)
            };
            let video_vit_budget = remaining_vit_after_ff.saturating_sub(img_vit_reserve);
            let per_chunk_vit_patches = if total_vit_chunks > 0 {
                ((video_vit_budget / total_vit_chunks).clamp(16, 448)).saturating_mul(4)
            } else {
                0
            };

            let mut prepared_video_vits: Vec<ImageInput> = Vec::new();
            let mut prepared_video_vaes: Vec<(usize, ImageInput)> = Vec::new();
            let mut video_vit_tokens = 0usize;
            let mut video_vae_tokens = 0usize;

            for (slot_idx, item) in decoded_refs.iter().enumerate() {
                if let DecodedRefItem::Video(v) = item {
                    // Guarantee both target sides stay <= 896 (vision_p2048 canvas) even for ultrawide clips.
                    let min_s = v.src_width.min(v.src_height).max(1);
                    let max_s = v.src_width.max(v.src_height).max(1);
                    let canvas_pixel_cap = ((896usize * 896usize * min_s) / max_s).max(16_384);
                    let mut v_vae_cfg = vae_video_cfg;
                    v_vae_cfg.max_pixels = v_vae_cfg.max_pixels.min(canvas_pixel_cap);
                    let mut v_vit_cfg = vit_video_cfg;
                    v_vit_cfg.max_pixels = v_vit_cfg.max_pixels.min(canvas_pixel_cap);

                    let vae_total_patches_cap = per_lat_vae_patches.saturating_mul(v.vae_chunks);
                    let vae_input = image_proc
                        .describe_video_mp4_with_config(
                            v.mp4_bytes.clone(),
                            v_vae_cfg,
                            max_video_bytes,
                            vae_total_patches_cap,
                        )
                        .map_err(|error| error.admission_context(AdmissionError::Image))?;
                    let vae_g = vae_input.description.geometry;
                    let vae_chunks = usize::try_from(vae_g.grid_thw[0]).unwrap_or(1).max(1);
                    let vae_chunk_patches = vae_g.patches / vae_chunks;
                    let lat_frames = 1 + vae_chunks.saturating_sub(1) / 2;
                    video_vae_tokens = video_vae_tokens
                        .saturating_add(lat_frames.saturating_mul(vae_chunk_patches));
                    prepared_video_vaes.push((slot_idx, vae_input));

                    let vit_total_patches_cap = per_chunk_vit_patches.saturating_mul(v.vit_chunks);
                    let vit_input = image_proc
                        .describe_video_mp4_with_config(
                            v.mp4_bytes.clone(),
                            v_vit_cfg,
                            max_video_bytes,
                            vit_total_patches_cap,
                        )
                        .map_err(|error| error.admission_context(AdmissionError::Image))?;
                    video_vit_tokens =
                        video_vit_tokens.saturating_add(vit_input.description.geometry.tokens);
                    prepared_video_vits.push(vit_input);
                }
            }

            if video_vae_tokens > variant_ref_max {
                return Err(Error::admission(
                    AdmissionError::Context,
                    format!(
                        "reference video latent tokens ({video_vae_tokens}) exceed prepared capacity of {variant_ref_max}"
                    ),
                ));
            }
            let fixed_vit = first_frame_vit_tokens.saturating_add(video_vit_tokens);
            if fixed_vit > total_vit_budget {
                return Err(Error::admission(
                    AdmissionError::Context,
                    format!(
                        "reference media exceeds prepared vision token budget ({fixed_vit} > {total_vit_budget})"
                    ),
                ));
            }
            let mut available_image_vit_tokens = total_vit_budget.saturating_sub(fixed_vit);
            let available_image_vae_tokens = variant_ref_max.saturating_sub(video_vae_tokens);

            let build_inputs = |fitted_imgs: Vec<RgbImage>| -> Result<crate::model::PreparedInput> {
                let mut shared_inputs: Vec<ImageInput> = Vec::with_capacity(
                    decoded_refs.len() + usize::from(prepared_first_frame.is_some()),
                );
                if let Some(ref ff) = prepared_first_frame {
                    shared_inputs.push(ff.clone());
                }
                let mut img_iter = fitted_imgs.into_iter();
                let mut vid_vit_iter = prepared_video_vits.iter();
                for item in &decoded_refs {
                    match item {
                        DecodedRefItem::Image(_) => {
                            let img = img_iter.next().ok_or("missing fitted reference image")?;
                            let description = image_proc
                                .describe_image(&img)
                                .map_err(|error| error.admission_context(AdmissionError::Image))?;
                            shared_inputs.push(ImageInput {
                                description,
                                source: ImageSource::Decoded(Arc::new(img)),
                            });
                        }
                        DecodedRefItem::Video(_) => {
                            let vit = vid_vit_iter
                                .next()
                                .ok_or("missing prepared reference video ViT stream")?;
                            shared_inputs.push(vit.clone());
                        }
                    }
                }
                let mut prepared_cond = crate::model::prepare_image_inputs(
                    &config,
                    &frontend,
                    Some(&image_proc),
                    &rendered,
                    shared_inputs,
                )
                .map_err(|error| error.admission_context(AdmissionError::Invalid))?;

                // Tag each ViT vision step with `[media_kind, slot_index, chunk_index, total_chunks]`:
                // - media_kind 2: first_frame (ViT + Wan2.2 VAE T=1 -> first_frame_latent)
                // - media_kind 0: reference image (ViT + Wan2.2 VAE T=1 -> ref_latents)
                // - media_kind 4: reference video 2.0 fps ViT-only chunk (ViT only)
                let mut idx = 0usize;
                if has_first_frame && idx < prepared_cond.conditioned_inputs.len() {
                    prepared_cond.conditioned_inputs[idx].media_meta = [2, 0, 0, 1];
                    idx += 1;
                }
                let mut vit_meta_iter = prepared_video_vits.iter();
                for (slot_idx, item) in decoded_refs.iter().enumerate() {
                    match item {
                        DecodedRefItem::Image(_) => {
                            if idx < prepared_cond.conditioned_inputs.len() {
                                prepared_cond.conditioned_inputs[idx].media_meta =
                                    [0, slot_idx as i32, 0, 1];
                                idx += 1;
                            }
                        }
                        DecodedRefItem::Video(_) => {
                            if let Some(vit) = vit_meta_iter.next() {
                                let chunks = usize::try_from(vit.description.geometry.grid_thw[0])
                                    .unwrap_or(1)
                                    .max(1);
                                for c in 0..chunks {
                                    if idx < prepared_cond.conditioned_inputs.len() {
                                        prepared_cond.conditioned_inputs[idx].media_meta =
                                            [4, slot_idx as i32, c as i32, chunks as i32];
                                        idx += 1;
                                    }
                                }
                            }
                        }
                    }
                }

                // Append decoupled 12.5 fps Wan2.2 VAE-only video chunks (`media_kind = 3`,
                // empty `token_span` and `feature_range` so Qwen3.5 text context stays compact).
                for (slot_idx, vae_vid) in &prepared_video_vaes {
                    if let ImageSource::VideoClip(clip) = &vae_vid.source {
                        let g = vae_vid.description.geometry;
                        let chunks = usize::try_from(g.grid_thw[0]).unwrap_or(1).max(1);
                        let chunk_patches = g.patches / chunks;
                        let chunk_tokens = g.tokens / chunks;
                        let chunk_geometry = crate::frontend::images::ImageGeometry {
                            height: g.height,
                            width: g.width,
                            grid_thw: [1, g.grid_thw[1], g.grid_thw[2]],
                            patches: chunk_patches,
                            tokens: chunk_tokens,
                        };
                        for c in 0..chunks {
                            let frame_start = c * clip.chunk_frames();
                            let frame_end =
                                (frame_start + clip.chunk_frames()).min(clip.frame_count());
                            let identity = vae_vid
                                .description
                                .video_chunk_identities
                                .get(c)
                                .copied()
                                .unwrap_or(vae_vid.description.identity);
                            prepared_cond.conditioned_inputs.push(
                                crate::frontend::images::PreparedImageInput::new(
                                    ImageInput {
                                        description: crate::frontend::images::ImageDescription {
                                            identity,
                                            width: vae_vid.description.width,
                                            height: vae_vid.description.height,
                                            geometry: chunk_geometry,
                                            video_chunk_timestamps_ms: Vec::new(),
                                            video_chunk_identities: Vec::new(),
                                        },
                                        source: ImageSource::VideoChunk {
                                            clip: clip.clone(),
                                            frame_range: frame_start..frame_end,
                                        },
                                    },
                                    0..0,
                                    0..0,
                                    image_proc.clone(),
                                )
                                .with_media_meta([3, *slot_idx as i32, c as i32, chunks as i32]),
                            );
                        }
                    }
                }
                Ok(prepared_cond)
            };

            let fitted = fit_reference_images_to_budget(
                &image_proc,
                &raw_ref_images,
                max_patch_cap,
                MAX_VIDEO_REF_IMAGE_SIDE,
                req_image_scale,
                available_image_vit_tokens,
                available_image_vae_tokens,
                max_prompt_tokens,
            )?;
            let mut prepared_cond = build_inputs(fitted)?;
            if prepared_cond.tokens.len() > max_prompt_tokens && !raw_ref_images.is_empty() {
                let overshoot = prepared_cond.tokens.len() - max_prompt_tokens;
                available_image_vit_tokens = available_image_vit_tokens.saturating_sub(overshoot);
                let refitted = fit_reference_images_to_budget(
                    &image_proc,
                    &raw_ref_images,
                    max_patch_cap,
                    MAX_VIDEO_REF_IMAGE_SIDE,
                    req_image_scale,
                    available_image_vit_tokens,
                    available_image_vae_tokens,
                    max_prompt_tokens,
                )?;
                prepared_cond = build_inputs(refitted)?;
            }
            if prepared_cond.tokens.len() > max_prompt_tokens {
                return Err(Error::admission(
                    AdmissionError::Context,
                    format!(
                        "prompt exceeds prepared diffusion token capacity of {max_prompt_tokens}"
                    ),
                ));
            }
            Ok::<_, Error>((
                prepared_cond.tokens,
                prepared_cond.data.positions,
                prepared_cond.data.vision_token_indices,
                prepared_cond.conditioned_inputs,
                image_variant_count + v_idx,
                format!("{}x{}", variant.width, variant.height),
                format_video_seconds(variant.frames, crate::model::video_encode_fps(variant.fps)),
            ))
        })
        .await;
        match result {
            Ok(Ok(p)) => p,
            Ok(Err(e)) => return images::rejection(&state, &req_id, "prepare", e),
            Err(_) => {
                return images::rejection(
                    &state,
                    &req_id,
                    "prepare",
                    Error::execution(ExecutionError::Worker, "frontend preparation worker failed"),
                );
            }
        }
    } else {
        let prompt_text = decoded.prompt.clone();
        let req_size = decoded.requested_size;
        let req_secs = decoded.requested_seconds;
        let req_fps = decoded.requested_fps;
        let result = tokio::task::spawn_blocking(move || {
            let _permit = frontend_permit;
            let (v_idx, variant) = resolve_video_variant(&caps, req_size, req_secs, req_fps)?;
            let prompt_tokens = frontend
                .render_prompt(&prompt_text)
                .map_err(|e| Error::admission(AdmissionError::Invalid, e.to_string()))?;
            Ok::<_, Error>((
                prompt_tokens,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                image_variant_count + v_idx,
                format!("{}x{}", variant.width, variant.height),
                format_video_seconds(variant.frames, crate::model::video_encode_fps(variant.fps)),
            ))
        })
        .await;
        match result {
            Ok(Ok(p)) => p,
            Ok(Err(e)) => return images::rejection(&state, &req_id, "prepare", e),
            Err(_) => {
                return images::rejection(
                    &state,
                    &req_id,
                    "prepare",
                    Error::execution(ExecutionError::Worker, "frontend tokenization worker failed"),
                );
            }
        }
    };

    let (
        prompt_tokens,
        prompt_positions,
        vision_token_indices,
        vision_images,
        resolution_index,
        size_label,
        seconds_label,
    ) = prepared;

    let input_vocab = state.runtime.config().contract.input_vocabulary;
    if prompt_tokens.iter().any(|&t| (t as usize) >= input_vocab) {
        return images::rejection(
            &state,
            &req_id,
            "prepare",
            Error::admission(
                AdmissionError::Invalid,
                "prompt contains token id outside prepared input vocabulary",
            ),
        );
    }
    let rejected_tokens = &state.runtime.config().contract.frontend.rejected_tokens;
    if prompt_tokens.iter().any(|t| rejected_tokens.contains(t)) {
        return images::rejection(
            &state,
            &req_id,
            "prepare",
            Error::admission(
                AdmissionError::Invalid,
                "prompt contains a token rejected by the prepared frontend",
            ),
        );
    }
    if prompt_tokens.len() > max_prompt_tokens {
        return images::rejection(
            &state,
            &req_id,
            "prepare",
            Error::admission(
                AdmissionError::Context,
                format!(
                    "prompt length {} exceeds prepared diffusion prompt capacity {max_prompt_tokens}",
                    prompt_tokens.len()
                ),
            ),
        );
    }

    let request_payload = DiffusionRequest {
        prompt_tokens,
        prompt_positions,
        vision_token_indices,
        vision_images,
        resolution_index,
        total_steps: decoded.total_steps,
        seed: decoded.seed,
        core_parameters: decoded.core_parameters,
    };

    let generation = match state.generate_video_diffusion(request_payload) {
        Ok(generation) => generation,
        Err(err) => return images::rejection(&state, &req_id, "submit", err),
    };

    let record = VideoJobRecord {
        id: req_id.clone(),
        object: "video".to_owned(),
        model: model_name,
        status: VideoJobStatus::Queued,
        progress: 0,
        size: size_label,
        seconds: seconds_label,
        created_at: images::unix_timestamp_secs(),
        completed_at: None,
        error: None,
    };

    match register_and_spawn_video_job(
        store,
        record.clone(),
        generation,
        ingress,
        Some(state.clone()),
    )
    .await
    {
        Ok(()) => images::with_request_id(Json(record).into_response(), &req_id),
        Err(err) => images::rejection(&state, &req_id, "storage", err),
    }
}

struct VideoJobIngressGuard {
    state: Option<Arc<HttpState>>,
    _ingress: Arc<OwnedSemaphorePermit>,
}

impl Drop for VideoJobIngressGuard {
    fn drop(&mut self) {
        // Update activity strictly before the permit field drops so idle sleep
        // measures from background video job completion or cancellation.
        if let Some(state) = &self.state {
            state.touch_activity();
        }
    }
}

async fn register_and_spawn_video_job(
    store: Arc<VideoStore>,
    record: VideoJobRecord,
    generation: DiffusionGeneration,
    ingress: Arc<OwnedSemaphorePermit>,
    activity_state: Option<Arc<HttpState>>,
) -> Result<()> {
    let ingress_guard = VideoJobIngressGuard {
        state: activity_state,
        _ingress: ingress,
    };
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let cancel_notify = Arc::new(tokio::sync::Notify::new());
    let (reg_tx, reg_rx) = tokio::sync::oneshot::channel::<Result<()>>();
    let job_id = record.id.clone();
    // Run registration inside the spawned driver task so a client disconnect while
    // `register_active` is awaiting disk sync still cancels `generation` and unlinks
    // the job rather than leaving an orphaned entry in `store.active`.
    tokio::spawn(async move {
        let _ingress_guard = ingress_guard;
        let reg_store = store.clone();
        let reg_cancel_flag = cancel_flag.clone();
        let reg_cancel_notify = cancel_notify.clone();
        let reg_result = tokio::task::spawn_blocking(move || {
            reg_store.register_active(record, reg_cancel_flag, reg_cancel_notify)
        })
        .await;
        let deleted = match reg_result {
            Ok(Ok(flag)) => flag,
            Ok(Err(err)) => {
                generation.cancel();
                let _ = reg_tx.send(Err(Error::execution(
                    ExecutionError::State,
                    format!("failed to persist initial video job metadata: {err}"),
                )));
                return;
            }
            Err(_) => {
                generation.cancel();
                let _ = reg_tx.send(Err(Error::execution(
                    ExecutionError::Worker,
                    "video metadata persistence worker failed",
                )));
                return;
            }
        };
        if reg_tx.send(Ok(())).is_err() {
            generation.cancel();
            let cleanup_store = store.clone();
            let cleanup_id = job_id.clone();
            let _ = tokio::task::spawn_blocking(move || {
                cleanup_store.delete(&cleanup_id);
            })
            .await;
            return;
        }
        drive_video_job(
            store,
            job_id,
            generation,
            cancel_flag,
            cancel_notify,
            deleted,
            _ingress_guard,
        )
        .await;
    });

    match reg_rx.await {
        Ok(res) => res,
        Err(_) => Err(Error::execution(
            ExecutionError::Worker,
            "video job registration task terminated unexpectedly",
        )),
    }
}

async fn fail_job_blocking(
    store: Arc<VideoStore>,
    id: String,
    code: &'static str,
    message: String,
    deleted: Arc<AtomicBool>,
) {
    let _ = tokio::task::spawn_blocking(move || {
        store.fail_job(&id, code, message, &deleted);
    })
    .await;
}

async fn drive_video_job(
    store: Arc<VideoStore>,
    id: String,
    mut generation: DiffusionGeneration,
    cancel_flag: Arc<AtomicBool>,
    cancel_notify: Arc<tokio::sync::Notify>,
    deleted: Arc<AtomicBool>,
    _ingress: VideoJobIngressGuard,
) {
    let video = loop {
        if cancel_flag.load(Ordering::Acquire) {
            generation.cancel();
            return;
        }
        let next_event = tokio::select! {
            biased;
            _ = cancel_notify.notified() => {
                generation.cancel();
                return;
            }
            ev = generation.events.recv() => ev,
        };
        match next_event {
            Some(DiffusionEvent::Progress { step, total_steps }) => {
                store.update_progress(&id, step, total_steps);
            }
            Some(DiffusionEvent::CompletedVideo(video)) => {
                break video;
            }
            Some(DiffusionEvent::Completed(_)) => {
                fail_job_blocking(
                    store,
                    id,
                    "server_error",
                    "video generation received unexpected image output".to_owned(),
                    deleted,
                )
                .await;
                return;
            }
            Some(DiffusionEvent::Error(err)) => {
                fail_job_blocking(store, id, "generation_failed", err.to_string(), deleted).await;
                return;
            }
            None => {
                if cancel_flag.load(Ordering::Acquire) {
                    return;
                }
                let err = generation.failure();
                fail_job_blocking(store, id, "generation_failed", err.to_string(), deleted).await;
                return;
            }
        }
    };

    if cancel_flag.load(Ordering::Acquire) || deleted.load(Ordering::Acquire) {
        return;
    }

    let bg_store = store.clone();
    let bg_id = id.clone();
    let bg_deleted = deleted.clone();
    let bg_res = tokio::task::spawn_blocking(move || {
        let audio = video.audio.as_ref().map(|a| tinymp4::AudioPcmF32 {
            sample_rate: a.sample_rate,
            channels: a.channels,
            planar: &a.planar,
        });
        match tinymp4::mux_mp4_pcm(&video.clip, audio) {
            Ok(mp4_bytes) => bg_store.complete_job(&bg_id, &mp4_bytes, &bg_deleted),
            Err(err) => bg_store.fail_job(&bg_id, "mux_failed", err.to_string(), &bg_deleted),
        }
    })
    .await;

    if bg_res.is_err() {
        fail_job_blocking(
            store,
            id,
            "mux_failed",
            "video muxing worker panicked".to_owned(),
            deleted,
        )
        .await;
    }
}

fn require_video_store(state: &HttpState) -> std::result::Result<Arc<VideoStore>, Response> {
    state.videos.clone().ok_or_else(|| {
        http::error(
            Protocol::Chat,
            StatusCode::BAD_REQUEST,
            "loaded model core does not support video generation",
        )
    })
}

/// Handler for `GET /v1/videos`.
pub(super) async fn list(State(state): State<Arc<HttpState>>) -> Response {
    let store = match require_video_store(&state) {
        Ok(store) => store,
        Err(resp) => return resp,
    };
    let items = tokio::task::spawn_blocking(move || store.list())
        .await
        .unwrap_or_default();
    Json(json!({
        "object": "list",
        "data": items,
    }))
    .into_response()
}

/// Handler for `GET /v1/videos/{id}`.
pub(super) async fn retrieve(
    State(state): State<Arc<HttpState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let store = match require_video_store(&state) {
        Ok(store) => store,
        Err(resp) => return resp,
    };
    if !is_valid_video_id(&id) {
        return http::error(
            Protocol::Chat,
            StatusCode::BAD_REQUEST,
            "invalid video id",
        );
    }
    let lookup_id = id.clone();
    let record = tokio::task::spawn_blocking(move || store.get(&lookup_id))
        .await
        .ok()
        .flatten();
    match record {
        Some(rec) => Json(rec).into_response(),
        None => http::error(
            Protocol::Chat,
            StatusCode::NOT_FOUND,
            format!("video '{id}' not found"),
        ),
    }
}

/// Handler for `DELETE /v1/videos/{id}`.
pub(super) async fn delete(
    State(state): State<Arc<HttpState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let store = match require_video_store(&state) {
        Ok(store) => store,
        Err(resp) => return resp,
    };
    if !is_valid_video_id(&id) {
        return http::error(
            Protocol::Chat,
            StatusCode::BAD_REQUEST,
            "invalid video id",
        );
    }
    let del_id = id.clone();
    let existed = tokio::task::spawn_blocking(move || store.delete(&del_id))
        .await
        .unwrap_or(false);
    if !existed {
        return http::error(
            Protocol::Chat,
            StatusCode::NOT_FOUND,
            format!("video '{id}' not found"),
        );
    }
    Json(json!({
        "id": id,
        "object": "video.deleted",
        "deleted": true,
    }))
    .into_response()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ByteRange {
    /// Valid single byte range `[start, end]` inclusive.
    Satisfiable(u64, u64),
    /// Syntactically valid byte range outside `0..total` (responds with `416`).
    Unsatisfiable,
    /// Syntactically invalid or unsupported multi-range header (ignored per RFC 9110 §14.2).
    Ignored,
}

/// Parse a single HTTP byte range (`bytes=start-end`, `bytes=start-`, `bytes=-suffix`)
/// against a file of length `total` per RFC 9110 §14.1.2 and §14.2.
pub(super) fn parse_byte_range(header_value: &str, total: u64) -> ByteRange {
    let Some(spec) = header_value.trim().strip_prefix("bytes=") else {
        return ByteRange::Ignored;
    };
    if spec.contains(',') {
        return ByteRange::Ignored;
    }
    let Some((start_s, end_s)) = spec.split_once('-') else {
        return ByteRange::Ignored;
    };
    let start_s = start_s.trim();
    let end_s = end_s.trim();
    if start_s.is_empty() {
        let Ok(suffix) = end_s.parse::<u64>() else {
            return ByteRange::Ignored;
        };
        if suffix == 0 || total == 0 {
            return ByteRange::Unsatisfiable;
        }
        let start = total.saturating_sub(suffix);
        return ByteRange::Satisfiable(start, total - 1);
    }
    let Ok(start) = start_s.parse::<u64>() else {
        return ByteRange::Ignored;
    };
    if !end_s.is_empty() {
        let Ok(e) = end_s.parse::<u64>() else {
            return ByteRange::Ignored;
        };
        if e < start {
            return ByteRange::Ignored;
        }
        if start >= total {
            return ByteRange::Unsatisfiable;
        }
        return ByteRange::Satisfiable(start, e.min(total - 1));
    }
    if start >= total {
        return ByteRange::Unsatisfiable;
    }
    ByteRange::Satisfiable(start, total - 1)
}

enum ContentPlan {
    Stream {
        status: StatusCode,
        total: u64,
        range: Option<(u64, u64)>,
        file: fs::File,
    },
    RangeNotSatisfiable {
        total: u64,
    },
}

/// Handler for `GET /v1/videos/{id}/content`.
pub(super) async fn content(
    State(state): State<Arc<HttpState>>,
    AxumPath(id): AxumPath<String>,
    headers: HeaderMap,
) -> Response {
    let store = match require_video_store(&state) {
        Ok(store) => store,
        Err(resp) => return resp,
    };
    if !is_valid_video_id(&id) {
        return http::error(
            Protocol::Chat,
            StatusCode::BAD_REQUEST,
            "invalid video id",
        );
    }
    let range_header = headers
        .get(header::RANGE)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);

    let lookup_id = id.clone();
    let result = tokio::task::spawn_blocking(move || {
        let Some(record) = store.get(&lookup_id) else {
            return Err((StatusCode::NOT_FOUND, format!("video '{lookup_id}' not found")));
        };
        match record.status {
            VideoJobStatus::Queued | VideoJobStatus::InProgress => {
                return Err((
                    StatusCode::CONFLICT,
                    format!("video '{lookup_id}' is not yet completed"),
                ));
            }
            VideoJobStatus::Failed => {
                return Err((
                    StatusCode::BAD_REQUEST,
                    format!("video '{lookup_id}' failed to generate"),
                ));
            }
            VideoJobStatus::Completed => {}
        }
        let mp4_path = store.mp4_path(&lookup_id);
        let mut file = fs::File::open(&mp4_path).map_err(|_| {
            (
                StatusCode::NOT_FOUND,
                format!("video content for '{lookup_id}' not found on disk"),
            )
        })?;
        let total = file
            .metadata()
            .map_err(|e| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("failed to stat video file: {e}"),
                )
            })?
            .len();

        if let Some(ref rh) = range_header {
            match parse_byte_range(rh, total) {
                ByteRange::Satisfiable(start, end) => {
                    file.seek(SeekFrom::Start(start)).map_err(|e| {
                        (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            format!("failed to seek video file: {e}"),
                        )
                    })?;
                    Ok(ContentPlan::Stream {
                        status: StatusCode::PARTIAL_CONTENT,
                        total,
                        range: Some((start, end)),
                        file,
                    })
                }
                ByteRange::Unsatisfiable => Ok(ContentPlan::RangeNotSatisfiable { total }),
                ByteRange::Ignored => Ok(ContentPlan::Stream {
                    status: StatusCode::OK,
                    total,
                    range: None,
                    file,
                }),
            }
        } else {
            Ok(ContentPlan::Stream {
                status: StatusCode::OK,
                total,
                range: None,
                file,
            })
        }
    })
    .await;

    match result {
        Ok(Ok(ContentPlan::RangeNotSatisfiable { total })) => Response::builder()
            .status(StatusCode::RANGE_NOT_SATISFIABLE)
            .header(header::CONTENT_RANGE, format!("bytes */{total}"))
            .header(header::ACCEPT_RANGES, "bytes")
            .body(Body::empty())
            .unwrap(),
        Ok(Ok(ContentPlan::Stream {
            status,
            total,
            range,
            file,
        })) => {
            let content_len = match range {
                Some((start, end)) => end - start + 1,
                None => total,
            };
            let mut builder = Response::builder()
                .status(status)
                .header(header::CONTENT_TYPE, "video/mp4")
                .header(header::ACCEPT_RANGES, "bytes")
                .header(header::CONTENT_LENGTH, content_len);
            if let Some((start, end)) = range {
                builder = builder.header(
                    header::CONTENT_RANGE,
                    format!("bytes {start}-{end}/{total}"),
                );
            }
            let stream = async_stream::stream! {
                let mut file_opt = Some(file);
                let mut remaining = content_len;
                while remaining > 0 {
                    let mut f = file_opt.take().expect("video file handle present");
                    let to_read = remaining.min(VIDEO_STREAM_CHUNK_BYTES as u64) as usize;
                    let read_res = tokio::task::spawn_blocking(move || {
                        let mut buf = vec![0u8; to_read];
                        let n = f.read(&mut buf)?;
                        buf.truncate(n);
                        Ok::<_, std::io::Error>((f, buf))
                    })
                    .await;
                    match read_res {
                        Ok(Ok((f, buf))) => {
                            if buf.is_empty() {
                                yield Err(std::io::Error::new(
                                    std::io::ErrorKind::UnexpectedEof,
                                    "video file truncated during streaming",
                                ));
                                break;
                            }
                            remaining -= buf.len() as u64;
                            file_opt = Some(f);
                            yield Ok(Bytes::from(buf));
                        }
                        Ok(Err(err)) => {
                            yield Err(err);
                            break;
                        }
                        Err(_) => {
                            yield Err(std::io::Error::other("video reader worker failed"));
                            break;
                        }
                    }
                }
            };
            builder.body(Body::from_stream(stream)).unwrap()
        }
        Ok(Err((status, message))) => http::error(Protocol::Chat, status, message),
        Err(_) => http::error(
            Protocol::Chat,
            StatusCode::INTERNAL_SERVER_ERROR,
            "video content worker panicked",
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Modality, contract::OutputKind};

    fn test_video_caps() -> CoreCapabilities {
        CoreCapabilities {
            input_modalities: vec![Modality::Text],
            output_modalities: vec![Modality::Video],
            logprobs: false,
            prompt_logprobs: false,
            image_editing: false,
            preview_images: false,
            image_outputs: Vec::new(),
            audio_outputs: Vec::new(),
            embedding_dim: None,
            score_dim: None,
            speech: None,
            video_outputs: vec![
                VideoOutputVariant {
                    graph_name: "decode_720p_5s".into(),
                    graph_index: 2,
                    buffer: "video_720p_5s".into(),
                    kind: OutputKind::VideoNv12U8,
                    width: 1280,
                    height: 720,
                    frames: 121,
                    fps: 24,
                    patch_tokens: 4096,
                    default_variant: true,
                    audio: None,
                },
                VideoOutputVariant {
                    graph_name: "decode_720p_10s".into(),
                    graph_index: 3,
                    buffer: "video_720p_10s".into(),
                    kind: OutputKind::VideoNv12U8,
                    width: 1280,
                    height: 720,
                    frames: 241,
                    fps: 24,
                    patch_tokens: 8192,
                    default_variant: false,
                    audio: None,
                },
                VideoOutputVariant {
                    graph_name: "decode_portrait_5s".into(),
                    graph_index: 4,
                    buffer: "video_portrait_5s".into(),
                    kind: OutputKind::VideoNv12U8,
                    width: 720,
                    height: 1280,
                    frames: 121,
                    fps: 24,
                    patch_tokens: 4096,
                    default_variant: false,
                    audio: None,
                },
            ],
            iteration_bounds: None,
        }
    }

    #[test]
    fn resolves_and_snaps_video_variants_by_size_and_seconds() {
        let caps = test_video_caps();
        let (idx, v) = resolve_video_variant(&caps, None, None, None).unwrap();
        assert_eq!(idx, 0);
        assert_eq!((v.width, v.height, v.frames), (1280, 720, 121));

        let (idx, _) = resolve_video_variant(&caps, Some((1280, 720)), Some(10.0), None).unwrap();
        assert_eq!(idx, 1);

        let (idx, _) = resolve_video_variant(&caps, Some((704, 1280)), Some(5.0), None).unwrap();
        assert_eq!(idx, 2);

        assert_eq!(format_video_seconds(120, 24), "5");
        assert_eq!(format_video_seconds(121, 24), "5.04");
    }

    #[test]
    fn video_store_recovers_stale_jobs_and_evicts_by_size() {
        let dir = std::env::temp_dir().join(format!(
            "flare_video_store_test_{}_{}",
            std::process::id(),
            images::os_random_seed()
        ));
        let store =
            VideoStore::open_with_limits(dir.clone(), 1024, Duration::from_secs(3600)).unwrap();

        // Persist an in-progress record directly, then reopen to verify startup recovery.
        let stale = VideoJobRecord {
            id: "vid_stale".into(),
            object: "video".into(),
            model: "test".into(),
            status: VideoJobStatus::InProgress,
            progress: 40,
            size: "1280x720".into(),
            seconds: "5".into(),
            created_at: 100,
            completed_at: None,
            error: None,
        };
        store.write_record(&stale).unwrap();
        drop(store);

        let reopened =
            VideoStore::open_with_limits(dir.clone(), 1200, Duration::from_secs(3600)).unwrap();
        let recovered = reopened.get("vid_stale").unwrap();
        assert_eq!(recovered.status, VideoJobStatus::Failed);
        assert_eq!(recovered.error.unwrap().code, "server_restarted");

        // Reject path traversal IDs.
        assert!(!is_valid_video_id("../escape"));
        assert!(!is_valid_video_id("foo/bar"));
        assert!(reopened.get("../escape").is_none());

        // Complete two 700-byte MP4s under a 1200-byte cap: oldest entry gets evicted.
        let rec1 = VideoJobRecord {
            id: "vid_old".into(),
            object: "video".into(),
            model: "test".into(),
            status: VideoJobStatus::Queued,
            progress: 0,
            size: "640x360".into(),
            seconds: "3".into(),
            created_at: 200,
            completed_at: None,
            error: None,
        };
        let del1 = reopened
            .register_active(
                rec1,
                Arc::new(AtomicBool::new(false)),
                Arc::new(tokio::sync::Notify::new()),
            )
            .unwrap();
        reopened.complete_job("vid_old", &vec![0u8; 700], &del1);
        std::thread::sleep(Duration::from_millis(20));

        let rec2 = VideoJobRecord {
            id: "vid_new".into(),
            object: "video".into(),
            model: "test".into(),
            status: VideoJobStatus::Queued,
            progress: 0,
            size: "640x360".into(),
            seconds: "3".into(),
            created_at: 201,
            completed_at: None,
            error: None,
        };
        let del2 = reopened
            .register_active(
                rec2,
                Arc::new(AtomicBool::new(false)),
                Arc::new(tokio::sync::Notify::new()),
            )
            .unwrap();
        reopened.complete_job("vid_new", &vec![1u8; 700], &del2);

        assert!(reopened.get("vid_new").is_some());
        assert!(reopened.get("vid_old").is_none());
        assert!(reopened.delete("vid_new"));
        assert!(!reopened.delete("vid_new"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_http_byte_ranges() {
        assert_eq!(parse_byte_range("bytes=0-99", 500), ByteRange::Satisfiable(0, 99));
        assert_eq!(parse_byte_range("bytes=5-5", 500), ByteRange::Satisfiable(5, 5));
        assert_eq!(parse_byte_range("bytes=100-", 500), ByteRange::Satisfiable(100, 499));
        assert_eq!(parse_byte_range("bytes=-50", 500), ByteRange::Satisfiable(450, 499));
        assert_eq!(parse_byte_range("bytes=0-9999", 500), ByteRange::Satisfiable(0, 499));
        assert_eq!(parse_byte_range("bytes=500-600", 500), ByteRange::Unsatisfiable);
        assert_eq!(parse_byte_range("bytes=500-", 500), ByteRange::Unsatisfiable);
        assert_eq!(parse_byte_range("bytes=-0", 500), ByteRange::Unsatisfiable);
        assert_eq!(parse_byte_range("bytes=0-0", 0), ByteRange::Unsatisfiable);
        assert_eq!(parse_byte_range("bytes=0-", 0), ByteRange::Unsatisfiable);
        assert_eq!(parse_byte_range("bytes=100-50", 500), ByteRange::Ignored);
        assert_eq!(parse_byte_range("bytes=abc", 500), ByteRange::Ignored);
        assert_eq!(parse_byte_range("bytes=0-10, 20-30", 500), ByteRange::Ignored);
        assert_eq!(parse_byte_range("items=0-10", 500), ByteRange::Ignored);
    }

    fn raw_text_frontend() -> crate::frontend::Frontend {
        let dir = std::env::temp_dir().join(format!(
            "flare-video-http-tok-{}-{}",
            std::process::id(),
            images::os_random_seed()
        ));
        fs::create_dir_all(&dir).unwrap();
        let tok_path = dir.join("tokenizer.json");
        let vocab: serde_json::Map<String, Value> = (0u32..128)
            .map(|i| (char::from(i as u8).to_string(), Value::from(i)))
            .collect();
        let tok_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": { "type": "Split", "pattern": { "Regex": "." }, "behavior": "Isolated", "invert": false },
            "post_processor": null,
            "decoder": null,
            "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "?" }
        });
        let raw = serde_json::to_vec(&tok_json).unwrap();
        use sha2::{Digest, Sha256};
        let digest = format!("{:x}", Sha256::digest(&raw));
        fs::write(&tok_path, &raw).unwrap();
        let settings = crate::frontend::FrontendSettings {
            prompt_encoder: crate::frontend::PromptEncoder::RawText,
            image_placeholder_token_id: None,
            tokenizer: crate::frontend::TokenizerSettings::default(),
            eos_token_ids: Vec::new(),
            template_encoding: crate::frontend::TemplateEncoding::default(),
            image: None,
            video: None,
        };
        let frontend = crate::frontend::Frontend::load_with_settings(
            crate::frontend::FrontendAssets {
                tokenizer: crate::frontend::Asset {
                    path: tok_path,
                    sha256: digest,
                    range: None,
                },
                tokens: crate::frontend::TokenizerSettings::default(),
                chat_template: None,
            },
            Map::new(),
            &settings,
        )
        .unwrap();
        let _ = fs::remove_dir_all(&dir);
        frontend
    }

    fn video_manifest_and_config() -> (crate::execution::ExecutionManifest, crate::model::ModelConfig) {
        use crate::execution::{BufferDescriptor, Dtype, GraphKind, InputBinding, OutputReadback};
        use crate::model::contract::{InputIndexing, OutputBinding, ValueBinding, ValueSource};

        let (mut manifest, mut config) =
            super::super::diffusion_runtime::tests::test_diffusion_manifest_and_config(Vec::new());

        let slots = manifest.request_capacity();
        // Add video_frames input buffer for DiffusionDenoise.
        let video_frames_offset = manifest.input_frame_bytes;
        manifest.input_frame_bytes += slots * 4;
        manifest.buffers.push(BufferDescriptor {
            name: "video_frames".into(),
            address: 0x0500_0000,
            nbytes: slots * 4,
            dtype: Dtype::Int32,
            shape: vec![slots],
            strides: vec![1],
        });
        for idx in 1..=3 {
            manifest.graphs[idx].input_bindings.push(InputBinding {
                buffer_name: "video_frames".into(),
                host_offset: video_frames_offset,
                nbytes: slots * 4,
            });
            config.contract.graphs[idx].inputs.push(ValueBinding {
                buffer: "video_frames".into(),
                source: ValueSource::VideoFrames,
                indexing: InputIndexing::SubmissionRow,
                value_offset: 0,
                padding: 0,
                tensor: String::new(),
                parameter: String::new(),
            });
        }

        // Replace the two RGB decode buffers/graphs (indices 4 and 5) with two NV12 video variants (first with stereo audio).
        let nv12_land_h = 360 * 3 / 2;
        let nv12_land_bytes = 24 * nv12_land_h * 640;
        let audio_samples = 24_000usize;
        let audio_bytes = 2 * audio_samples * 4;
        let nv12_port_h = 640 * 3 / 2;
        let nv12_port_bytes = 48 * nv12_port_h * 360;

        manifest.buffers.retain(|b| !b.name.starts_with("rgb_"));
        manifest.buffers.push(BufferDescriptor {
            name: "video_640x360".into(),
            address: 0x0600_0000,
            nbytes: nv12_land_bytes,
            dtype: Dtype::Uint8,
            shape: vec![1, 24, nv12_land_h, 640],
            strides: vec![nv12_land_bytes, nv12_land_h * 640, 640, 1],
        });
        manifest.buffers.push(BufferDescriptor {
            name: "audio_640x360".into(),
            address: 0x0700_0000,
            nbytes: audio_bytes,
            dtype: Dtype::Float32,
            shape: vec![1, 2, audio_samples],
            strides: vec![2 * audio_samples, audio_samples, 1],
        });
        manifest.buffers.push(BufferDescriptor {
            name: "video_360x640".into(),
            address: 0x0800_0000,
            nbytes: nv12_port_bytes,
            dtype: Dtype::Uint8,
            shape: vec![1, 48, nv12_port_h, 360],
            strides: vec![nv12_port_bytes, nv12_port_h * 360, 360, 1],
        });

        manifest.graphs[4].name = "decode_video_640x360".into();
        manifest.graphs[4].kind = GraphKind::DiffusionDecode;
        manifest.graphs[4].batch_capacity = 1;
        manifest.graphs[4].output_bindings = vec![
            OutputReadback {
                buffer_name: "video_640x360".into(),
                rank_zero_only: true,
            },
            OutputReadback {
                buffer_name: "audio_640x360".into(),
                rank_zero_only: true,
            },
        ];
        manifest.graphs[5].name = "decode_video_360x640".into();
        manifest.graphs[5].kind = GraphKind::DiffusionDecode;
        manifest.graphs[5].batch_capacity = 1;
        manifest.graphs[5].output_bindings = vec![OutputReadback {
            buffer_name: "video_360x640".into(),
            rank_zero_only: true,
        }];

        config.contract.graphs[4].graph = "decode_video_640x360".into();
        config.contract.graphs[4].outputs = vec![
            OutputBinding {
                buffer: "video_640x360".into(),
                kind: OutputKind::VideoNv12U8,
                rate_hz: 24,
                default_variant: true,
            },
            OutputBinding {
                buffer: "audio_640x360".into(),
                kind: OutputKind::AudioPcmF32,
                rate_hz: 24_000,
                default_variant: false,
            },
        ];
        config.contract.graphs[5].graph = "decode_video_360x640".into();
        config.contract.graphs[5].outputs = vec![OutputBinding {
            buffer: "video_360x640".into(),
            kind: OutputKind::VideoNv12U8,
            rate_hz: 24,
            default_variant: false,
        }];
        manifest.bind_video_outputs(&config.contract).unwrap();
        (manifest, config)
    }

    async fn http_call(
        addr: std::net::SocketAddr,
        method: &str,
        path: &str,
        headers: &[(&str, &str)],
        body: &[u8],
    ) -> (u16, HashMap<String, String>, Vec<u8>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let mut req = format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nContent-Length: {}\r\n",
            body.len()
        );
        for (k, v) in headers {
            req.push_str(&format!("{k}: {v}\r\n"));
        }
        req.push_str("\r\n");
        stream.write_all(req.as_bytes()).await.unwrap();
        if !body.is_empty() {
            stream.write_all(body).await.unwrap();
        }
        let mut resp = Vec::new();
        stream.read_to_end(&mut resp).await.unwrap();
        let split = resp.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        let head = std::str::from_utf8(&resp[..split]).unwrap();
        let mut lines = head.lines();
        let status: u16 = lines
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        let mut hdrs = HashMap::new();
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                hdrs.insert(k.trim().to_ascii_lowercase(), v.trim().to_owned());
            }
        }
        (status, hdrs, resp[split + 4..].to_vec())
    }

    async fn start_video_test_server(
        hold_denoise: Option<Arc<AtomicBool>>,
    ) -> (
        std::net::SocketAddr,
        tokio::task::JoinHandle<()>,
        Arc<super::super::diffusion_runtime::DiffusionRuntime>,
        Arc<Mutex<Vec<super::super::diffusion_runtime::tests::RecordedSubmission>>>,
        PathBuf,
    ) {
        let (manifest, config) = video_manifest_and_config();
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let recorded_exec = recorded.clone();
        let exec_manifest = manifest.clone();
        let runtime = Arc::new(
            super::super::diffusion_runtime::DiffusionRuntime::start_with_executor(
                &manifest,
                config,
                8,
                64,
                crate::scheduler::DiffusionPolicyConfig::default(),
                move || {
                    let mut exec =
                        super::super::diffusion_runtime::tests::MockDiffusionExecutor::new(
                            exec_manifest,
                            Arc::new(|_, _, _| Vec::new()),
                        );
                    exec.recorded = recorded_exec;
                    if let Some(gate) = hold_denoise {
                        exec.hold_gates
                            .insert(crate::execution::GraphKind::DiffusionDenoise, gate);
                    }
                    Ok(exec)
                },
            )
            .unwrap(),
        );
        let dir = std::env::temp_dir().join(format!(
            "flare-video-http-store-{}-{}",
            std::process::id(),
            images::os_random_seed()
        ));
        let store = Arc::new(VideoStore::open(dir.clone()).unwrap());
        let capabilities = Arc::new(runtime.capabilities().clone());
        let served_names = vec!["video-alias".to_owned()];
        let response_model =
            super::models::response_name(runtime.config(), &served_names).to_owned();
        let state = Arc::new(HttpState {
            first_response: Arc::new(super::super::latency::FirstResponseSamples::default()),
            log_to_stderr: false,
            runtime: super::super::ServingRuntime::Diffusion(runtime.clone()),
            capabilities,
            frontend: Arc::new(raw_text_frontend()),
            images: None,
            frontend_slots: Arc::new(tokio::sync::Semaphore::new(2)),
            ingress_slots: Arc::new(tokio::sync::Semaphore::new(8)),
            websockets: Arc::default(),
            max_body_bytes: 4 * 1024 * 1024,
            frontend_capacity: 2,
            ingress_capacity: 8,
            run: super::super::run_id(),
            ids: AtomicU64::new(1),
            api_key: None,
            allowed_origins: Vec::new(),
            videos: Some(store),
            voice_store: None,
            responses: Arc::new(crate::server::responses::ResponseStore::default()),
            continuations: Arc::new(crate::server::continuations::ContinuationStore::default()),
            served_names: served_names.clone(),
            thinking_token_budget: None,
            context_hint: String::new(),
            capacity_hint: String::new(),
            response_model,
            started: std::time::Instant::now(),
            generated: Mutex::new(std::collections::VecDeque::new()),
            accepting: Mutex::new(true),
            sleep_paused_admission: AtomicBool::new(false),
            sleep_on_idle: None,
            sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
            wake_on_request: false,
            last_activity_ms: AtomicU64::new(0),
            shutdown_tx: tokio::sync::watch::channel(false).0,
            admin_lock: Arc::new(tokio::sync::Mutex::new(())),
            in_flight_wake: Mutex::new(None),
            chat_prefixes: Mutex::new(crate::server::http::ChatPrefixCache::default()),
            prefill_pool: std::sync::OnceLock::new(),
        });
        let app = super::super::router(state, &served_names, 4 * 1024 * 1024);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let serving = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (addr, serving, runtime, recorded, dir)
    }

    #[tokio::test]
    async fn video_http_lifecycle_create_poll_list_range_and_delete() {
        let (addr, serving, runtime, recorded, dir) = start_video_test_server(None).await;

        let create_body = serde_json::to_vec(&json!({
            "model": "video-alias",
            "prompt": "ocean waves at dusk",
            "size": "1280x720",
            "seconds": 1
        }))
        .unwrap();
        let (status, _, body) = http_call(
            addr,
            "POST",
            "/v1/videos",
            &[("Content-Type", "application/json")],
            &create_body,
        )
        .await;
        assert_eq!(status, 200, "body: {}", String::from_utf8_lossy(&body));
        let created: VideoJobRecord = serde_json::from_slice(&body).unwrap();
        assert_eq!(created.object, "video");
        assert_eq!(created.model, "video-alias");
        assert_eq!(created.size, "640x360");
        assert_eq!(created.seconds, "1");
        let id = created.id.clone();

        // Poll until completion.
        let mut final_rec = created;
        for _ in 0..100 {
            let (st, _, b) = http_call(addr, "GET", &format!("/v1/videos/{id}"), &[], &[]).await;
            assert_eq!(st, 200);
            final_rec = serde_json::from_slice(&b).unwrap();
            if final_rec.status == VideoJobStatus::Completed {
                break;
            }
            assert_ne!(final_rec.status, VideoJobStatus::Failed, "{final_rec:?}");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(final_rec.status, VideoJobStatus::Completed);
        assert_eq!(final_rec.progress, 100);
        assert!(final_rec.completed_at.is_some());

        // Confirm DiffusionDenoise received video_frames == 24.
        {
            let subs = recorded.lock().unwrap();
            let denoise = subs
                .iter()
                .find(|s| s.kind == crate::execution::GraphKind::DiffusionDenoise)
                .expect("expected denoise submission");
            let vf = i32::from_le_bytes(denoise.uploads["video_frames"][0..4].try_into().unwrap());
            assert_eq!(vf, 24);
        }

        // List jobs.
        let (st, _, b) = http_call(addr, "GET", "/v1/videos", &[], &[]).await;
        assert_eq!(st, 200);
        let list: Value = serde_json::from_slice(&b).unwrap();
        assert_eq!(list["object"], "list");
        assert_eq!(list["data"].as_array().unwrap().len(), 1);
        assert_eq!(list["data"][0]["id"], id);

        // Fetch full MP4 content (must contain ftyp, moov, mdat, avc1, and co-emitted fLaC).
        let (st, hdrs, mp4) =
            http_call(addr, "GET", &format!("/v1/videos/{id}/content"), &[], &[]).await;
        assert_eq!(st, 200);
        assert_eq!(hdrs.get("content-type").map(String::as_str), Some("video/mp4"));
        assert_eq!(hdrs.get("accept-ranges").map(String::as_str), Some("bytes"));
        assert_eq!(&mp4[4..8], b"ftyp");
        assert!(mp4.windows(4).any(|w| w == b"avc1"));
        assert!(mp4.windows(4).any(|w| w == b"fLaC"));

        // Partial Range request.
        let (st, hdrs, slice) = http_call(
            addr,
            "GET",
            &format!("/v1/videos/{id}/content"),
            &[("Range", "bytes=0-15")],
            &[],
        )
        .await;
        assert_eq!(st, 206);
        assert_eq!(slice.len(), 16);
        assert_eq!(slice, mp4[0..16]);
        assert_eq!(
            hdrs.get("content-range").map(String::as_str),
            Some(format!("bytes 0-15/{}", mp4.len()).as_str())
        );

        // Unsatisfiable Range request.
        let (st, _, _) = http_call(
            addr,
            "GET",
            &format!("/v1/videos/{id}/content"),
            &[("Range", "bytes=999999999-")],
            &[],
        )
        .await;
        assert_eq!(st, 416);

        // Delete removes both metadata and MP4.
        let (st, _, b) = http_call(addr, "DELETE", &format!("/v1/videos/{id}"), &[], &[]).await;
        assert_eq!(st, 200);
        let del: Value = serde_json::from_slice(&b).unwrap();
        assert_eq!(del["deleted"], true);
        assert_eq!(del["object"], "video.deleted");

        let (st, _, _) = http_call(addr, "GET", &format!("/v1/videos/{id}"), &[], &[]).await;
        assert_eq!(st, 404);

        serving.abort();
        let _ = runtime.close();
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn video_http_rejects_negative_prompt_unknown_model_and_unsupported_i2v() {
        let (addr, serving, runtime, _, dir) = start_video_test_server(None).await;

        let neg_body = serde_json::to_vec(&json!({
            "prompt": "a forest",
            "negative_prompt": "blurry"
        }))
        .unwrap();
        let (st, _, _) = http_call(
            addr,
            "POST",
            "/v1/videos",
            &[("Content-Type", "application/json")],
            &neg_body,
        )
        .await;
        assert_eq!(st, 400);

        let bad_model = serde_json::to_vec(&json!({
            "model": "wrong-model",
            "prompt": "a forest"
        }))
        .unwrap();
        let (st, _, _) = http_call(
            addr,
            "POST",
            "/v1/videos",
            &[("Content-Type", "application/json")],
            &bad_model,
        )
        .await;
        assert_eq!(st, 400);

        // input_reference on T2V-only video core must be rejected with 400.
        let i2v_body = serde_json::to_vec(&json!({
            "prompt": "animate this",
            "input_reference": "data:image/png;base64,iVBORw0KGgo="
        }))
        .unwrap();
        let (st, _, _) = http_call(
            addr,
            "POST",
            "/v1/videos",
            &[("Content-Type", "application/json")],
            &i2v_body,
        )
        .await;
        assert_eq!(st, 400);

        serving.abort();
        let _ = runtime.close();
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn video_http_delete_cancels_in_flight_job() {
        let gate = Arc::new(AtomicBool::new(false));
        let (addr, serving, runtime, _, dir) = start_video_test_server(Some(gate.clone())).await;

        let body = serde_json::to_vec(&json!({ "prompt": "slow video" })).unwrap();
        let (st, _, resp) = http_call(
            addr,
            "POST",
            "/v1/videos",
            &[("Content-Type", "application/json")],
            &body,
        )
        .await;
        assert_eq!(st, 200);
        let created: VideoJobRecord = serde_json::from_slice(&resp).unwrap();
        let id = created.id;

        // Content before completion must return 409 Conflict.
        let (st, _, _) =
            http_call(addr, "GET", &format!("/v1/videos/{id}/content"), &[], &[]).await;
        assert_eq!(st, 409);

        // Delete while held in-flight cancels the job and removes files.
        let (st, _, _) = http_call(addr, "DELETE", &format!("/v1/videos/{id}"), &[], &[]).await;
        assert_eq!(st, 200);

        // Release gate and confirm no late artifact appears on disk.
        gate.store(true, Ordering::Release);
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(!dir.join(format!("{id}.mp4")).exists());
        assert!(!dir.join(format!("{id}.json")).exists());

        serving.abort();
        let _ = runtime.close();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn video_store_sweeps_orphaned_mp4_and_prevents_fail_delete_resurrection() {
        let dir = std::env::temp_dir().join(format!(
            "flare-video-store-edge-{}-{}",
            std::process::id(),
            images::os_random_seed()
        ));
        let store = VideoStore::open(dir.clone()).unwrap();

        // 1. Orphaned .mp4 without a .json index must be removed by sweep().
        let orphan_mp4 = dir.join("vid_orphan_001.mp4");
        fs::write(&orphan_mp4, vec![0xAAu8; 2048]).unwrap();
        store.sweep();
        assert!(
            !orphan_mp4.exists(),
            "sweep() must unlink orphaned .mp4 files lacking a .json index"
        );

        // 2. Startup recovery removes leftover .mp4 for Queued/InProgress/Failed jobs.
        let stale_rec = VideoJobRecord {
            id: "vid_stale_001".into(),
            object: "video".into(),
            model: "m".into(),
            status: VideoJobStatus::InProgress,
            progress: 50,
            size: "640x360".into(),
            seconds: "1".into(),
            created_at: 100,
            completed_at: None,
            error: None,
        };
        store.write_record(&stale_rec).unwrap();
        let stale_mp4 = dir.join("vid_stale_001.mp4");
        fs::write(&stale_mp4, vec![0xBBu8; 1024]).unwrap();
        drop(store);

        let reopened = VideoStore::open(dir.clone()).unwrap();
        assert!(
            !stale_mp4.exists(),
            "recover_on_startup() must remove leftover .mp4 for interrupted jobs"
        );
        let recovered = reopened.get("vid_stale_001").unwrap();
        assert_eq!(recovered.status, VideoJobStatus::Failed);

        // 3. Racing delete() against fail_job() must never resurrect <id>.json on disk.
        let rec = VideoJobRecord {
            id: "vid_race_001".into(),
            object: "video".into(),
            model: "m".into(),
            status: VideoJobStatus::InProgress,
            progress: 10,
            size: "640x360".into(),
            seconds: "1".into(),
            created_at: 200,
            completed_at: None,
            error: None,
        };
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let cancel_notify = Arc::new(tokio::sync::Notify::new());
        let deleted = reopened
            .register_active(rec, cancel_flag, cancel_notify)
            .unwrap();
        // Simulate delete() setting deleted=true and unlinking files while fail_job runs.
        assert!(reopened.delete("vid_race_001"));
        reopened.fail_job("vid_race_001", "generation_failed", "boom".into(), &deleted);
        assert!(
            !dir.join("vid_race_001.json").exists(),
            "fail_job must not resurrect a deleted job record"
        );
        assert!(reopened.get("vid_race_001").is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn video_http_streams_multichunk_content_echoes_alias_rejects_bad_multipart_and_counts_metric() {
        let (addr, serving, runtime, _, dir) = start_video_test_server(None).await;

        // 1. Omitted model echoes advertised --served-model-name ("video-alias") and increments metric.
        let body = serde_json::to_vec(&json!({ "prompt": "echo alias test" })).unwrap();
        let (st, _, resp) = http_call(
            addr,
            "POST",
            "/v1/videos",
            &[("Content-Type", "application/json")],
            &body,
        )
        .await;
        assert_eq!(st, 200, "body: {}", String::from_utf8_lossy(&resp));
        let created: VideoJobRecord = serde_json::from_slice(&resp).unwrap();
        assert_eq!(created.model, "video-alias");
        let id = created.id.clone();

        // Wait for completion.
        for _ in 0..100 {
            let (_, _, b) = http_call(addr, "GET", &format!("/v1/videos/{id}"), &[], &[]).await;
            let rec: VideoJobRecord = serde_json::from_slice(&b).unwrap();
            if rec.status == VideoJobStatus::Completed {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        // Verify /metrics increments flare_http_requests_total{api="videos"}.
        let (st, _, metrics_body) = http_call(addr, "GET", "/metrics", &[], &[]).await;
        assert_eq!(st, 200);
        let metrics_text = String::from_utf8_lossy(&metrics_body);
        assert!(
            metrics_text.contains("flare_http_requests_total{api=\"videos\"} 1\n"),
            "expected videos request metric == 1, got:\n{metrics_text}"
        );

        // 2. Multi-chunk (>64 KiB) streaming over GET /v1/videos/{id}/content (200 and 206 Range).
        let big_payload: Vec<u8> = (0..(200 * 1024)).map(|i| ((i * 31) & 0xFF) as u8).collect();
        fs::write(dir.join(format!("{id}.mp4")), &big_payload).unwrap();

        let (st, hdrs, full) =
            http_call(addr, "GET", &format!("/v1/videos/{id}/content"), &[], &[]).await;
        assert_eq!(st, 200);
        assert_eq!(
            hdrs.get("content-length").map(String::as_str),
            Some(big_payload.len().to_string().as_str())
        );
        assert_eq!(full, big_payload);

        let range_start = 50_000usize;
        let range_end = 150_000usize;
        let (st, hdrs, partial) = http_call(
            addr,
            "GET",
            &format!("/v1/videos/{id}/content"),
            &[("Range", &format!("bytes={range_start}-{range_end}"))],
            &[],
        )
        .await;
        assert_eq!(st, 206);
        assert_eq!(
            hdrs.get("content-range").map(String::as_str),
            Some(format!("bytes {range_start}-{range_end}/{}", big_payload.len()).as_str())
        );
        assert_eq!(partial, big_payload[range_start..=range_end]);

        // 3. Multipart POST /v1/videos with non-identity Content-Encoding must return 415.
        let boundary = "----flarevidtest";
        let mp_body = format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nhello\r\n--{boundary}--\r\n"
        );
        let (st, _, _) = http_call(
            addr,
            "POST",
            "/v1/videos",
            &[
                (
                    "Content-Type",
                    &format!("multipart/form-data; boundary={boundary}"),
                ),
                ("Content-Encoding", "gzip"),
            ],
            mp_body.as_bytes(),
        )
        .await;
        assert_eq!(st, 415);

        // 4. Invalid / multi-range Range headers are ignored per RFC 9110 §14.2 (200 OK).
        for bad_range in ["bytes=abc", "bytes=0-10, 20-30"] {
            let (st, _, full_body) = http_call(
                addr,
                "GET",
                &format!("/v1/videos/{id}/content"),
                &[("Range", bad_range)],
                &[],
            )
            .await;
            assert_eq!(st, 200, "expected 200 for ignored Range '{bad_range}'");
            assert_eq!(full_body, big_payload);
        }

        // 5. Unsupported standard fields (including `"n": false`) are rejected with 400;
        // both JSON `"stream": false` and multipart `stream=false` are accepted.
        for field_body in [
            json!({ "prompt": "a cat", "n": 2 }),
            json!({ "prompt": "a cat", "n": false }),
            json!({ "prompt": "a cat", "quality": "high" }),
            json!({ "prompt": "a cat", "stream": true }),
        ] {
            let bytes = serde_json::to_vec(&field_body).unwrap();
            let (st, _, _) = http_call(
                addr,
                "POST",
                "/v1/videos",
                &[("Content-Type", "application/json")],
                &bytes,
            )
            .await;
            assert_eq!(st, 400, "expected 400 for {field_body}");
        }

        let mp_stream_false = format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nhello\r\n\
             --{boundary}\r\nContent-Disposition: form-data; name=\"stream\"\r\n\r\nfalse\r\n--{boundary}--\r\n"
        );
        let (st, _, _) = http_call(
            addr,
            "POST",
            "/v1/videos",
            &[(
                "Content-Type",
                &format!("multipart/form-data; boundary={boundary}"),
            )],
            mp_stream_false.as_bytes(),
        )
        .await;
        assert_eq!(st, 200);

        let mp_stream_true = format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nhello\r\n\
             --{boundary}\r\nContent-Disposition: form-data; name=\"stream\"\r\n\r\ntrue\r\n--{boundary}--\r\n"
        );
        let (st, _, _) = http_call(
            addr,
            "POST",
            "/v1/videos",
            &[(
                "Content-Type",
                &format!("multipart/form-data; boundary={boundary}"),
            )],
            mp_stream_true.as_bytes(),
        )
        .await;
        assert_eq!(st, 400);

        serving.abort();
        let _ = runtime.close();
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn video_store_delete_stores_notify_permit_and_skips_unnecessary_sweeps() {
        let dir = std::env::temp_dir().join(format!(
            "flare-video-store-sweep-{}-{}",
            std::process::id(),
            images::os_random_seed()
        ));
        let store =
            VideoStore::open_with_limits(dir.clone(), 100 * 1024, Duration::from_secs(3600))
                .unwrap();
        assert_eq!(store.sweep_state.lock().unwrap().sweep_count, 1);

        // Completing a job well under max_bytes within VIDEO_SWEEP_INTERVAL does not rescan.
        let rec1 = VideoJobRecord {
            id: "vid_small_001".into(),
            object: "video".into(),
            model: "m".into(),
            status: VideoJobStatus::Queued,
            progress: 0,
            size: "640x360".into(),
            seconds: "1".into(),
            created_at: 100,
            completed_at: None,
            error: None,
        };
        let del1 = store
            .register_active(
                rec1,
                Arc::new(AtomicBool::new(false)),
                Arc::new(tokio::sync::Notify::new()),
            )
            .unwrap();
        store.complete_job("vid_small_001", &vec![0u8; 512], &del1);
        assert_eq!(
            store.sweep_state.lock().unwrap().sweep_count,
            1,
            "completion under byte budget and sweep interval should skip O(N) directory scan"
        );

        // Deleting a job before `cancel_notify.notified()` is polled must still wake immediately
        // via `notify_one()`'s stored permit (closing the lost-wakeup race).
        let rec2 = VideoJobRecord {
            id: "vid_cancel_001".into(),
            object: "video".into(),
            model: "m".into(),
            status: VideoJobStatus::Queued,
            progress: 0,
            size: "640x360".into(),
            seconds: "1".into(),
            created_at: 101,
            completed_at: None,
            error: None,
        };
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let cancel_notify = Arc::new(tokio::sync::Notify::new());
        let _del2 = store
            .register_active(rec2, cancel_flag.clone(), cancel_notify.clone())
            .unwrap();
        assert!(store.delete("vid_cancel_001"));
        assert!(cancel_flag.load(Ordering::Acquire));
        tokio::time::timeout(Duration::from_millis(50), cancel_notify.notified())
            .await
            .expect("delete() must store a Notify permit so an unpolled waiter wakes immediately");

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn client_disconnect_during_register_active_cancels_and_cleans_up_job() {
        let (manifest, config) = video_manifest_and_config();
        let exec_manifest = manifest.clone();
        let hold_gate = Arc::new(AtomicBool::new(false));
        let gate_exec = hold_gate.clone();
        let runtime = Arc::new(
            super::super::diffusion_runtime::DiffusionRuntime::start_with_executor(
                &manifest,
                config,
                4,
                16,
                crate::scheduler::DiffusionPolicyConfig::default(),
                move || {
                    let mut exec =
                        super::super::diffusion_runtime::tests::MockDiffusionExecutor::new(
                            exec_manifest,
                            Arc::new(|_, _, _| Vec::new()),
                        );
                    exec.hold_gates
                        .insert(crate::execution::GraphKind::DiffusionDenoise, gate_exec);
                    Ok(exec)
                },
            )
            .unwrap(),
        );
        let dir = std::env::temp_dir().join(format!(
            "flare-video-disconnect-{}-{}",
            std::process::id(),
            images::os_random_seed()
        ));
        let store = Arc::new(VideoStore::open(dir.clone()).unwrap());
        let ingress_sem = Arc::new(tokio::sync::Semaphore::new(1));
        let permit = Arc::new(ingress_sem.clone().acquire_owned().await.unwrap());
        let mut gens = runtime
            .generate(vec![DiffusionRequest {
                prompt_tokens: vec![1, 2, 3],
                prompt_positions: vec![[0, 0, 0], [1, 1, 1], [2, 2, 2]],
                vision_token_indices: Vec::new(),
                vision_images: Vec::new(),
                resolution_index: 0,
                total_steps: 2,
                seed: 7,
                core_parameters: CoreParameters::default(),
            }])
            .unwrap();
        let generation = gens.pop().unwrap();
        let record = VideoJobRecord {
            id: "vid_disconnect_001".into(),
            object: "video".into(),
            model: "m".into(),
            status: VideoJobStatus::Queued,
            progress: 0,
            size: "640x360".into(),
            seconds: "1".into(),
            created_at: 100,
            completed_at: None,
            error: None,
        };

        // Hold `store.active` while polling `register_and_spawn_video_job` once and then
        // dropping the future (simulating an HTTP client disconnect mid-`register_active`).
        let active_guard = store.active.lock().unwrap();
        {
            let mut fut = Box::pin(register_and_spawn_video_job(
                store.clone(),
                record,
                generation,
                permit,
                None,
            ));
            let waker = std::task::Waker::noop();
            let mut cx = std::task::Context::from_waker(waker);
            assert!(std::future::Future::poll(fut.as_mut(), &mut cx).is_pending());
        }
        // Wait until `register_active` has written `<id>.json` and is parked on `store.active`.
        for _ in 0..100 {
            if dir.join("vid_disconnect_001.json").exists() {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        drop(active_guard);

        // The spawned task must detect the dropped `reg_rx`, cancel generation, unlink `.json`,
        // remove the entry from `store.active`, and release the ingress permit.
        let mut cleaned = false;
        for _ in 0..100 {
            let active_empty = store.active.lock().unwrap().is_empty();
            let json_gone = !dir.join("vid_disconnect_001.json").exists();
            let permit_free = ingress_sem.available_permits() == 1;
            if active_empty && json_gone && permit_free {
                cleaned = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(
            cleaned,
            "client disconnect during register_active must not leak active job, metadata, or ingress permit"
        );
        assert!(store.get("vid_disconnect_001").is_none());

        hold_gate.store(true, Ordering::Release);
        let _ = runtime.close();
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn video_http_idle_sleep_holds_during_job_and_wakes_on_request() {
        use crate::execution::{SleepController, SleepLevel, SleepOutcome, SleepStatus, WakeOutcome};
        use std::sync::atomic::AtomicUsize;

        struct VideoMockSleep {
            sleep_calls: AtomicUsize,
            wake_calls: AtomicUsize,
            state: Mutex<SleepStatus>,
        }
        impl SleepController for VideoMockSleep {
            fn validate(&self, _level: SleepLevel) -> Result<()> {
                Ok(())
            }
            fn status(&self) -> SleepStatus {
                *self.state.lock().unwrap()
            }
            fn sleep(&self, level: SleepLevel) -> Result<SleepOutcome> {
                self.sleep_calls.fetch_add(1, Ordering::AcqRel);
                let mut s = self.state.lock().unwrap();
                s.is_sleeping = true;
                s.level = Some(level.as_u8());
                s.reclaimed_bytes = 20u64 << 30;
                Ok(SleepOutcome {
                    level: level.as_u8(),
                    reclaimed_bytes: 20u64 << 30,
                    kept_mapped_bytes: 0,
                    host_backup_bytes: 20u64 << 30,
                })
            }
            fn wake(&self) -> Result<WakeOutcome> {
                self.wake_calls.fetch_add(1, Ordering::AcqRel);
                let mut s = self.state.lock().unwrap();
                *s = SleepStatus::default();
                Ok(WakeOutcome {
                    restored_bytes: 20u64 << 30,
                })
            }
        }

        let (manifest, config) = video_manifest_and_config();
        let denoise_gate = Arc::new(AtomicBool::new(false));
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let recorded_exec = recorded.clone();
        let gate_exec = denoise_gate.clone();
        let exec_manifest = manifest.clone();
        let runtime = Arc::new(
            super::super::diffusion_runtime::DiffusionRuntime::start_with_executor(
                &manifest,
                config,
                8,
                64,
                crate::scheduler::DiffusionPolicyConfig::default(),
                move || {
                    let mut exec =
                        super::super::diffusion_runtime::tests::MockDiffusionExecutor::new(
                            exec_manifest,
                            Arc::new(|_, _, _| Vec::new()),
                        );
                    exec.recorded = recorded_exec;
                    exec.hold_gates
                        .insert(crate::execution::GraphKind::DiffusionDenoise, gate_exec);
                    Ok(exec)
                },
            )
            .unwrap(),
        );
        let mock_sleep = Arc::new(VideoMockSleep {
            sleep_calls: AtomicUsize::new(0),
            wake_calls: AtomicUsize::new(0),
            state: Mutex::new(SleepStatus::default()),
        });
        runtime.attach_sleep_controller(mock_sleep.clone());

        let dir = std::env::temp_dir().join(format!(
            "flare-video-idle-sleep-{}-{}",
            std::process::id(),
            images::os_random_seed()
        ));
        let store = Arc::new(VideoStore::open(dir.clone()).unwrap());
        let capabilities = Arc::new(runtime.capabilities().clone());
        let served_names = vec!["video-alias".to_owned()];
        let response_model =
            super::models::response_name(runtime.config(), &served_names).to_owned();
        let (shutdown_tx, _) = tokio::sync::watch::channel(false);
        let state = Arc::new(HttpState {
            first_response: Arc::new(super::super::latency::FirstResponseSamples::default()),
            log_to_stderr: false,
            runtime: super::super::ServingRuntime::Diffusion(runtime.clone()),
            capabilities,
            frontend: Arc::new(raw_text_frontend()),
            images: None,
            frontend_slots: Arc::new(tokio::sync::Semaphore::new(2)),
            ingress_slots: Arc::new(tokio::sync::Semaphore::new(8)),
            websockets: Arc::default(),
            max_body_bytes: 4 * 1024 * 1024,
            frontend_capacity: 2,
            ingress_capacity: 8,
            run: super::super::run_id(),
            ids: AtomicU64::new(1),
            api_key: None,
            allowed_origins: Vec::new(),
            videos: Some(store),
            voice_store: None,
            responses: Arc::new(crate::server::responses::ResponseStore::default()),
            continuations: Arc::new(crate::server::continuations::ContinuationStore::default()),
            served_names: served_names.clone(),
            thinking_token_budget: None,
            context_hint: String::new(),
            capacity_hint: String::new(),
            response_model,
            started: std::time::Instant::now(),
            generated: Mutex::new(std::collections::VecDeque::new()),
            accepting: Mutex::new(true),
            sleep_paused_admission: AtomicBool::new(false),
            sleep_on_idle: Some(Duration::from_millis(80)),
            sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
            wake_on_request: true,
            last_activity_ms: AtomicU64::new(0),
            shutdown_tx: shutdown_tx.clone(),
            admin_lock: Arc::new(tokio::sync::Mutex::new(())),
            in_flight_wake: Mutex::new(None),
            chat_prefixes: Mutex::new(crate::server::http::ChatPrefixCache::default()),
            prefill_pool: std::sync::OnceLock::new(),
        });

        let idle_state = state.clone();
        let idle_task = tokio::spawn(async move {
            super::super::idle_sleep_loop(idle_state, Duration::from_millis(80)).await;
        });

        let app = super::super::router(state.clone(), &served_names, 4 * 1024 * 1024);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let serving = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        // 1. Wait for automatic idle sleep on pure-diffusion video server.
        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        while !runtime.sleep_status().is_sleeping && std::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        assert!(runtime.sleep_status().is_sleeping);
        assert_eq!(mock_sleep.sleep_calls.load(Ordering::Acquire), 1);

        // 2. POST /v1/videos wakes the sleeping server transparently and enqueues the video job.
        let create_body = serde_json::to_vec(&json!({
            "model": "video-alias",
            "prompt": "glacier calving",
            "size": "640x360",
            "seconds": 1
        }))
        .unwrap();
        let (status, _, body) = http_call(
            addr,
            "POST",
            "/v1/videos",
            &[("Content-Type", "application/json")],
            &create_body,
        )
        .await;
        assert_eq!(status, 200, "body: {}", String::from_utf8_lossy(&body));
        let created: VideoJobRecord = serde_json::from_slice(&body).unwrap();
        assert!(!runtime.sleep_status().is_sleeping);
        assert_eq!(mock_sleep.wake_calls.load(Ordering::Acquire), 1);

        // 3. Even after HTTP POST /v1/videos returned 200, the background drive_video_job holds
        //    its VideoJobIngressGuard so idle_sleep_loop does not sleep mid-generation.
        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        while std::time::Instant::now() < deadline {
            if recorded
                .lock()
                .unwrap()
                .iter()
                .any(|s| s.kind == crate::execution::GraphKind::DiffusionDenoise)
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        tokio::time::sleep(Duration::from_millis(160)).await;
        assert!(
            !runtime.sleep_status().is_sleeping,
            "idle sleep must not trigger while background video job is running"
        );
        assert_eq!(mock_sleep.sleep_calls.load(Ordering::Acquire), 1);

        // 4. Release generation -> job completes -> server automatically returns to sleep.
        denoise_gate.store(true, Ordering::Release);
        let mut completed = false;
        for _ in 0..100 {
            let (st, _, b) =
                http_call(addr, "GET", &format!("/v1/videos/{}", created.id), &[], &[]).await;
            assert_eq!(st, 200);
            let rec: VideoJobRecord = serde_json::from_slice(&b).unwrap();
            if rec.status == VideoJobStatus::Completed {
                completed = true;
                break;
            }
            assert_ne!(rec.status, VideoJobStatus::Failed, "{rec:?}");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(completed, "video job must complete after releasing denoise gate");

        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        while !runtime.sleep_status().is_sleeping && std::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        assert!(
            runtime.sleep_status().is_sleeping,
            "server must return to idle sleep after background video job finishes"
        );
        assert_eq!(mock_sleep.sleep_calls.load(Ordering::Acquire), 2);

        let _ = shutdown_tx.send(true);
        let _ = idle_task.await;
        serving.abort();
        let shutdown = runtime.close();
        assert!(shutdown.drained);
        assert!(shutdown.error.is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn generated_video_ids_are_valid_128_bit_random_identifiers() {
        let mut seen = std::collections::HashSet::new();
        for _ in 0..32 {
            let id = format!("vid_{}", super::super::random_id_hex().unwrap());
            assert_eq!(id.len(), 36);
            assert!(id.starts_with("vid_"));
            assert!(is_valid_video_id(&id));
            assert!(seen.insert(id));
        }
    }

    #[test]
    fn resolve_video_sparse_attn_presets_and_overrides() {
        use crate::model::contract::{CoreParameter, CoreParameterRange};

        let (_manifest, config) = video_manifest_and_config();
        let no_sparse = config.contract.clone();
        let mut contract = config.contract;
        contract.core_parameters = vec![
            CoreParameter {
                name: "sparse_tau".into(),
                default_value: 0.0,
                range: Some(CoreParameterRange { min: 0.0, max: 10.0 }),
            },
            CoreParameter {
                name: "sparse_tau_min".into(),
                default_value: 0.0,
                range: Some(CoreParameterRange { min: 0.0, max: 10.0 }),
            },
            CoreParameter {
                name: "sparse_start_percent".into(),
                default_value: 1.0,
                range: Some(CoreParameterRange { min: 0.0, max: 1.0 }),
            },
        ];

        // Omitted -> exact dense default (`off`)
        let empty = serde_json::json!({}).as_object().unwrap().clone();
        let def = resolve_video_core_parameters(&contract, &empty).unwrap();
        assert_eq!(def.get("sparse_tau").copied(), Some(0.0));
        assert_eq!(def.get("sparse_tau_min").copied(), Some(0.0));
        assert_eq!(def.get("sparse_start_percent").copied(), Some(1.0));

        // Presets
        for (preset, exp) in [
            ("off", (0.0f32, 0.0f32, 1.0f32)),
            ("quality", (0.90f32, 0.40f32, 0.31f32)),
            ("balanced", (1.40f32, 0.60f32, 0.12f32)),
            ("fast", (1.75f32, 0.75f32, 0.06f32)),
        ] {
            let obj = serde_json::json!({ "sparse_attn": preset })
                .as_object()
                .unwrap()
                .clone();
            let got = resolve_video_core_parameters(&contract, &obj).unwrap();
            assert_eq!(got.get("sparse_tau").copied(), Some(exp.0));
            assert_eq!(got.get("sparse_tau_min").copied(), Some(exp.1));
            assert_eq!(got.get("sparse_start_percent").copied(), Some(exp.2));
        }

        // Preset + explicit per-field override
        let overridden = serde_json::json!({
            "sparse_attn": "balanced",
            "sparse_tau": 1.15
        })
        .as_object()
        .unwrap()
        .clone();
        let got = resolve_video_core_parameters(&contract, &overridden).unwrap();
        assert_eq!(got.get("sparse_tau").copied(), Some(1.15f32));
        assert_eq!(got.get("sparse_tau_min").copied(), Some(0.60f32));
        assert_eq!(got.get("sparse_start_percent").copied(), Some(0.12f32));

        // Invalid preset -> 400
        let bad = serde_json::json!({ "sparse_attn": "turbo" })
            .as_object()
            .unwrap()
            .clone();
        assert!(resolve_video_core_parameters(&contract, &bad).is_err());

        // Unsupported core rejects non-off presets cleanly
        let req_fast = serde_json::json!({ "sparse_attn": "fast" })
            .as_object()
            .unwrap()
            .clone();
        assert!(resolve_video_core_parameters(&no_sparse, &req_fast).is_err());
        let req_off = serde_json::json!({ "sparse_attn": "off" })
            .as_object()
            .unwrap()
            .clone();
        assert!(resolve_video_core_parameters(&no_sparse, &req_off).is_ok());
    }
}
