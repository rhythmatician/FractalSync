//! Native project host protocol. The long-lived process compiles once per edit;
//! filesystem/HTTP/UI orchestration remains outside the domain implementation.
use runtime_core::project::{CompiledProject, Project, ProjectFrame};
use runtime_core::project_audio::{self, PreparedAudio};
use runtime_core::project_landmark_path::NativeAtlasCache;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

const MAX_DOCUMENT: u64 = 16 * 1024 * 1024;
// Prepared evidence grows with recording length. It is not authored JSON;
// ordinary long songs must not miss cache merely by exceeding document size.
const MAX_AUDIO_CACHE: u64 = 128 * 1024 * 1024;
const MAX_ASSET: u64 = 1024 * 1024 * 1024;

fn read_bounded(path: &Path, limit: u64) -> Result<Vec<u8>, String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    if file.metadata().map_err(|e| e.to_string())?.len() > limit {
        return Err("file exceeds the supported size limit".into());
    }
    let mut bytes = Vec::new();
    file.take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() as u64 > limit {
        return Err("file exceeds the supported size limit".into());
    }
    Ok(bytes)
}

fn parse_bytes(bytes: &[u8]) -> Result<Project, String> {
    let text = std::str::from_utf8(bytes).map_err(|e| e.to_string())?;
    runtime_core::project::parse_json(text)
}

fn inspect_archive(path: &Path) -> Result<Project, String> {
    let mut archive = zip::ZipArchive::new(File::open(path).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    if archive.len() > 4096 {
        return Err("too many archive members".into());
    }
    let mut names = BTreeSet::new();
    for i in 0..archive.len() {
        let entry = archive.by_index(i).map_err(|e| e.to_string())?;
        if !names.insert(entry.name().to_string()) {
            return Err("duplicate archive member".into());
        }
    }
    let mut entry = archive
        .by_name("project.fractalsync")
        .map_err(|_| "portable archive has no project.fractalsync")?;
    if entry.size() > MAX_DOCUMENT {
        return Err("project document is too large".into());
    }
    let mut bytes = Vec::new();
    entry
        .by_ref()
        .take(MAX_DOCUMENT + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() as u64 > MAX_DOCUMENT {
        return Err("project document is too large".into());
    }
    let project = parse_bytes(&bytes)?;
    drop(entry);
    let mut expected = BTreeSet::from(["project.fractalsync".to_string()]);
    let mut total = 0u64;
    for asset in &project.assets {
        let location = asset
            .location
            .as_ref()
            .ok_or("portable asset has no relative location")?;
        expected.insert(location.clone());
        let entry = archive
            .by_name(location)
            .map_err(|_| format!("portable asset missing: {}", asset.name))?;
        if entry.size() != asset.byte_length || entry.size() > MAX_ASSET {
            return Err(format!("portable asset size mismatch: {}", asset.name));
        }
        total = total
            .checked_add(entry.size())
            .ok_or("archive size overflow")?;
        if total > 4 * MAX_ASSET {
            return Err("portable archive exceeds 4 GiB".into());
        }
    }
    if names != expected {
        return Err("unexpected archive members; refusing a lossy import".into());
    }
    Ok(project)
}

fn read_project(path: &Path) -> Result<Project, String> {
    let mut signature = [0u8; 4];
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let count = file.read(&mut signature).map_err(|e| e.to_string())?;
    if count == 4 && signature == *b"PK\x03\x04" {
        inspect_archive(path)
    } else {
        parse_bytes(&read_bounded(path, MAX_DOCUMENT)?)
    }
}

fn contained_file(root: &Path, location: &str) -> Result<PathBuf, String> {
    let root = root.canonicalize().map_err(|e| e.to_string())?;
    let path = root
        .join(location)
        .canonicalize()
        .map_err(|e| e.to_string())?;
    if !path.starts_with(&root) || !path.is_file() {
        return Err("asset is outside the project directory".into());
    }
    Ok(path)
}

fn copy_verified(
    mut input: impl Read,
    mut output: impl Write,
    size: u64,
    expected: &str,
) -> Result<(), String> {
    if size > MAX_ASSET {
        return Err("asset exceeds 1 GiB".into());
    }
    let mut hash = Sha256::new();
    let mut copied = 0u64;
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let n = input.read(&mut buffer).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        copied += n as u64;
        if copied > size {
            return Err("asset size changed".into());
        }
        hash.update(&buffer[..n]);
        output.write_all(&buffer[..n]).map_err(|e| e.to_string())?;
    }
    if copied != size || format!("{:x}", hash.finalize()) != expected {
        return Err("asset content hash/length mismatch".into());
    }
    Ok(())
}

fn pack(project: &Project, root: &Path, output: &Path) -> Result<(), String> {
    project.validate()?;
    let mut original_locations = BTreeMap::new();
    for asset in &project.assets {
        if let Some(location) = &asset.location {
            if let Some((hash, length)) =
                original_locations.insert(location, (&asset.sha256, asset.byte_length))
            {
                if hash != &asset.sha256 || length != asset.byte_length {
                    return Err("conflicting assets share one archive location".into());
                }
            }
        }
    }
    let mut portable = project.clone();
    for asset in &mut portable.assets {
        asset.location = Some(format!("media/{}", asset.sha256));
    }
    let file = File::create(output).map_err(|e| e.to_string())?;
    let mut zip = zip::ZipWriter::new(BufWriter::new(file));
    // JSON first; media stored without redundant compression. Opening only reads
    // this small member and the central directory, never the audio payload.
    let options =
        zip::write::FileOptions::default().compression_method(zip::CompressionMethod::Stored);
    zip.start_file("project.fractalsync", options)
        .map_err(|e| e.to_string())?;
    zip.write_all(portable.to_json()?.as_bytes())
        .map_err(|e| e.to_string())?;
    let mut seen = BTreeMap::new();
    for asset in &project.assets {
        let location = asset
            .location
            .as_ref()
            .ok_or_else(|| format!("missing asset: {}", asset.name))?;
        let bundled_location = format!("media/{}", asset.sha256);
        if let Some((hash, length)) =
            seen.insert(bundled_location.clone(), (&asset.sha256, asset.byte_length))
        {
            if hash != &asset.sha256 || length != asset.byte_length {
                return Err("conflicting assets share one archive location".into());
            }
            continue;
        }
        let path = contained_file(root, location)?;
        zip.start_file(&bundled_location, options)
            .map_err(|e| e.to_string())?;
        copy_verified(
            File::open(path).map_err(|e| e.to_string())?,
            &mut zip,
            asset.byte_length,
            &asset.sha256,
        )?;
    }
    zip.finish()
        .map_err(|e| e.to_string())?
        .flush()
        .map_err(|e| e.to_string())
}

fn unpack(path: &Path, root: &Path) -> Result<Project, String> {
    let mut project = inspect_archive(path)?;
    fs::create_dir_all(root.join("media")).map_err(|e| e.to_string())?;
    let root = root.canonicalize().map_err(|e| e.to_string())?;
    let media = root
        .join("media")
        .canonicalize()
        .map_err(|e| e.to_string())?;
    if !media.starts_with(&root) || media == root {
        return Err("media directory is outside the project".into());
    }
    let mut archive = zip::ZipArchive::new(File::open(path).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    for asset in &mut project.assets {
        let source = asset
            .location
            .as_ref()
            .ok_or("missing archive asset location")?;
        let location = format!("media/{}", asset.sha256);
        let destination = media.join(&asset.sha256);
        let temporary = media.join(format!("{:032x}.importing", rand::random::<u128>()));
        let result = (|| {
            let mut output = File::options()
                .write(true)
                .create_new(true)
                .open(&temporary)
                .map_err(|e| e.to_string())?;
            copy_verified(
                archive.by_name(source).map_err(|e| e.to_string())?,
                &mut output,
                asset.byte_length,
                &asset.sha256,
            )?;
            output.sync_all().map_err(|e| e.to_string())?;
            fs::rename(&temporary, &destination).map_err(|e| e.to_string())?;
            Ok::<_, String>(())
        })();
        if result.is_err() {
            let _ = fs::remove_file(&temporary);
        }
        result?;
        asset.location = Some(location);
    }
    Ok(project)
}

#[derive(Default)]
struct Session {
    compiled: Option<CompiledProject>,
    audio: BTreeMap<String, (String, PreparedAudio)>,
    /// Last valid drag candidate. Reuses its solved path for the next preview;
    /// it never replaces the installed document until an ordinary load/update.
    map_draft: Option<CompiledProject>,
    landmark_atlas: RefCell<NativeAtlasCache>,
    preparation: Option<PreparationCheckpoint>,
}

/// A preparation batch may change geometry after its first decoded source.
/// Retain the exact accepted state until all source preparation succeeds.
struct PreparationCheckpoint {
    compiled: Option<CompiledProject>,
    audio: BTreeMap<String, (String, PreparedAudio)>,
    map_draft: Option<CompiledProject>,
}

impl Session {
    fn project(&self) -> Result<&CompiledProject, String> {
        self.compiled
            .as_ref()
            .ok_or_else(|| "no project is open".into())
    }
    fn binding_key(project: &Project, source_id: &str) -> Result<String, String> {
        project_audio::binding_identity(project, source_id)
    }
    fn load(&mut self, project: Project) -> Result<Value, String> {
        let audio: Vec<_> = self
            .audio
            .iter()
            .filter(|(id, (key, _))| Self::binding_key(&project, id).is_ok_and(|next| &next == key))
            .map(|(id, (_, audio))| (id.as_str(), audio))
            .collect();
        let compiled = CompiledProject::compile_reusing_with_audio(
            project,
            self.map_draft.as_ref().or(self.compiled.as_ref()),
            &audio,
        )?;
        self.audio.retain(|id, (key, _)| {
            Self::binding_key(compiled.project(), id).is_ok_and(|next| &next == key)
        });
        let result = serde_json::to_value(compiled.project()).map_err(|e| e.to_string())?;
        self.compiled = Some(compiled);
        self.map_draft = None;
        // Prepared providers retained by load() are precisely those matched
        // during preflight. Reuse only an exact candidate's derived atlas.
        self.landmark_atlas
            .get_mut()
            .retain_for(self.compiled.as_ref().unwrap().project());
        Ok(result)
    }
    fn frame(&self, time: f64) -> Result<Value, String> {
        self.frame_for(self.project()?, time)
    }
    fn frame_for(&self, compiled: &CompiledProject, time: f64) -> Result<Value, String> {
        serde_json::to_value(self.evaluate_with_audio(
            compiled,
            time,
            &self.matching_audio(compiled),
        )?)
        .map_err(|e| e.to_string())
    }
    fn matching_audio<'a>(
        &'a self,
        compiled: &CompiledProject,
    ) -> Vec<(&'a str, &'a PreparedAudio)> {
        self.audio
            .iter()
            .filter(|(id, (key, _))| {
                Self::binding_key(compiled.project(), id).is_ok_and(|candidate| &candidate == key)
            })
            .map(|(id, (_, audio))| (id.as_str(), audio))
            .collect()
    }
    fn evaluate_with_audio(
        &self,
        compiled: &CompiledProject,
        time: f64,
        audio: &[(&str, &PreparedAudio)],
    ) -> Result<ProjectFrame, String> {
        self.landmark_atlas
            .borrow_mut()
            .evaluate(compiled, time, audio)
    }
    fn validate_inverse_camera(
        &self,
        compiled: &CompiledProject,
        start: f64,
        end: f64,
    ) -> Result<Option<runtime_core::project_landmark_validation::Report>, String> {
        // Authenticate source recipes once for the whole check, then evaluate
        // the same native frames as preview/export without JSON round trips.
        let audio = self.matching_audio(compiled);
        let times: Vec<_> = audio
            .iter()
            .flat_map(|(_, source)| source.observation_times())
            .filter(|time| *time >= start && *time <= end)
            .collect();
        runtime_core::project_landmark_validation::validate(compiled, start, end, &times, |time| {
            self.evaluate_with_audio(compiled, time, &audio).map(|_| ())
        })
    }
    fn landmark_authoring(&self, input: &Value) -> Result<Value, String> {
        use runtime_core::project_inverse_landmark::{self, InverseBranch};
        use runtime_core::project_landmark_camera::{
            self as camera, Landmark, Reference, ReferenceEvent,
        };
        let text = |key: &str| {
            input[key]
                .as_str()
                .ok_or_else(|| format!("missing string {key}"))
        };
        let number = |key: &str| {
            input[key]
                .as_f64()
                .ok_or_else(|| format!("missing number {key}"))
        };
        let time = number("time_seconds")?;
        let action = text("action")?;
        let installed = self.project()?;
        let project = installed.project();
        if action == "validate_path" {
            let validation = self
                .validate_inverse_camera(installed, time, project.duration_seconds)?
                .ok_or("no inverse landmark reference to check at or after this time")?;
            return Ok(
                json!({"validation": validation,"atlas_reports":self.landmark_atlas.borrow().reports()}),
            );
        }
        let frame = self.evaluate_with_audio(installed, time, &self.matching_audio(installed))?;
        let c = [
            frame.parameters["julia.seed_real"],
            frame.parameters["julia.seed_imag"],
        ];
        let base_center = [
            frame.parameters["camera.center_real"],
            frame.parameters["camera.center_imag"],
        ];
        let center = frame
            .camera_tracking
            .as_ref()
            .map_or(base_center, |f| f.center);
        if action == "candidates" {
            let include_inverse = match input.get("include_inverse") {
                None => false,
                Some(value) => value.as_bool().ok_or("include_inverse must be boolean")?,
            };
            let inverse_catalog = if include_inverse {
                let dimension = |key: &str| {
                    input[key]
                        .as_u64()
                        .and_then(|value| u32::try_from(value).ok())
                        .ok_or_else(|| format!("missing or invalid viewport dimension: {key}"))
                };
                Some(project_inverse_landmark::catalog(
                    c,
                    center,
                    frame.parameters["camera.zoom"],
                    frame.parameters["camera.rotation"],
                    dimension("viewport_width")?,
                    dimension("viewport_height")?,
                )?)
            } else {
                None
            };
            return Ok(json!({
                "time_seconds": time,
                "candidates": camera::candidates(c, center, frame.parameters["camera.zoom"], frame.parameters["camera.rotation"])?,
                "inverse_catalog": inverse_catalog,
                "camera_tracking": frame.camera_tracking,
            }));
        }
        if frame
            .camera_tracking
            .as_ref()
            .is_some_and(|f| f.transitioning)
        {
            return Err("finish the current landmark transition before authoring another".into());
        }
        let moving = match input.get("moving_chart") {
            None => false,
            Some(value) => value.as_bool().ok_or("moving_chart must be boolean")?,
        };
        if moving && (action != "latch" || input.get("inverse_branch").is_none()) {
            return Err("moving_chart requires an inverse branch latch".into());
        }
        let target = match action {
            "latch" => {
                match (input.get("landmark"), input.get("inverse_branch")) {
                    (Some(value), None) => {
                        let landmark: Landmark =
                            serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
                        landmark.sample(c)?;
                        Reference::Landmark { landmark }
                    }
                    (None, Some(value)) => {
                        let branch: InverseBranch =
                            serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
                        if branch.initial_c != c {
                            return Err("inverse landmark selection is stale; choose a landmark at the current resolved preview".into());
                        }
                        branch.sample(c)?;
                        if moving {
                            Reference::MovingInverse { branch: runtime_core::project_landmark_atlas::MovingBranch::from_inverse(branch)? }
                        } else {
                            Reference::InverseBranch { branch }
                        }
                    }
                    _ => return Err("latch requires exactly one landmark or inverse_branch".into()),
                }
            }
            "release" => {
                if input.get("landmark").is_some() || input.get("inverse_branch").is_some() {
                    return Err("release does not accept a new landmark identity".into());
                }
                let tracking = frame
                    .camera_tracking
                    .as_ref()
                    .ok_or("no tracked landmark to release")?;
                if !tracking.reference.is_tracking() {
                    return Err("no tracked landmark to release".into());
                }
                Reference::Fixed {
                    offset: tracking.reference_offset,
                }
            }
            _ => return Err("unknown landmark authoring operation".into()),
        };
        let planned_release = match input.get("release_time_seconds") {
            Some(value) if target.is_inverse() => {
                Some(value.as_f64().ok_or("invalid planned release time")?)
            }
            Some(_) => {
                return Err(
                    "a planned release is only supported with an inverse landmark latch".into(),
                )
            }
            None => None,
        };
        if planned_release.is_none() && input.get("release_event_id").is_some() {
            return Err("release_event_id requires a planned release time".into());
        }
        let transition = number("transition_seconds")?;
        let event_id = text("event_id")?;
        let mut draft = project.landmark_camera.clone().unwrap_or_default();
        draft.insert(
            ReferenceEvent {
                id: event_id.into(),
                time_seconds: time,
                transition_seconds: transition,
                target,
            },
            project.duration_seconds,
        )?;
        let compile_draft = |draft: &camera::LandmarkCamera, previous: &CompiledProject| {
            let mut candidate = project.clone();
            candidate.landmark_camera = Some(draft.clone());
            CompiledProject::compile_reusing(candidate, Some(previous))
        };
        let mut compiled = compile_draft(&draft, installed)?;
        if let Some(release_time) = planned_release {
            if !release_time.is_finite()
                || release_time < time + transition
                || release_time + transition > project.duration_seconds
            {
                return Err("planned release must follow the latch transition and finish within the project".into());
            }
            if project.landmark_camera.as_ref().is_some_and(|camera| {
                camera.events.iter().any(|event| {
                    event.time_seconds > time && event.time_seconds < release_time + transition
                })
            }) {
                return Err("planned release crosses another camera reference event".into());
            }
            // Bound the candidate before evaluating a moving atlas. At the
            // exact release start the blend weight is zero, so its temporary
            // destination does not affect the captured outgoing reference.
            let release_id = text("release_event_id")?;
            draft.insert(
                ReferenceEvent {
                    id: release_id.into(),
                    time_seconds: release_time,
                    transition_seconds: transition,
                    target: Reference::Fixed { offset: [0.0, 0.0] },
                },
                project.duration_seconds,
            )?;
            compiled = compile_draft(&draft, &compiled)?;
            let release_frame = self
                .evaluate_with_audio(&compiled, release_time, &self.matching_audio(&compiled))
                .map_err(|error| {
                    format!("inverse landmark path check failed at {release_time:.9} s: {error}")
                })?;
            let offset = release_frame
                .camera_tracking
                .ok_or("missing inverse reference for planned release")?
                .reference_offset;
            draft
                .events
                .iter_mut()
                .find(|event| event.id == release_id)
                .ok_or("missing planned release")?
                .target = Reference::Fixed { offset };
            compiled = compile_draft(&draft, &compiled)?;
        }
        // The changed target contributes until the following transition ends.
        // The checker also includes the previous inverse target during the
        // new transition, even when the new target is a fixed release offset.
        let index = draft
            .events
            .iter()
            .position(|event| event.id == event_id)
            .ok_or("missing camera draft event")?;
        let end = draft
            .events
            .get(index + 1)
            .map_or(project.duration_seconds, |event| {
                event.time_seconds + event.transition_seconds
            });
        let validation = self.validate_inverse_camera(&compiled, time, end)?;
        self.frame_for(&compiled, time)?;
        self.frame_for(&compiled, time + transition)?;
        Ok(
            json!({"landmark_camera": draft, "validation": validation,"atlas_reports":self.landmark_atlas.borrow().reports()}),
        )
    }
    fn trace_for(
        &self,
        compiled: &CompiledProject,
        start: f64,
        end: f64,
        points: usize,
    ) -> Result<Vec<Value>, String> {
        if !start.is_finite()
            || !end.is_finite()
            || start < 0.0
            || end < start
            || end > compiled.project().duration_seconds
            || !(2..=4096).contains(&points)
        {
            return Err("invalid trace range or point count".into());
        }
        let mut frames = Vec::with_capacity(points);
        for i in 0..points {
            let time = start + (end - start) * i as f64 / (points - 1) as f64;
            frames.push(match self.frame_for(compiled, time) {
                Ok(frame) => frame,
                Err(error) => json!({"time_seconds":time,"authored":compiled.authored(time)?,
                    "parameters":{},"sources":{},"parameter_stacks":{},
                    "musical_position":compiled.transport().position_at_seconds(time)?,
                    "ready":false,"error":error}),
            });
        }
        Ok(frames)
    }
    fn map_preview(&mut self, input: &Value) -> Result<Value, String> {
        use runtime_core::project_map_authoring::{project_handles, project_nodes};
        use runtime_core::project_map_drive::{
            render_mandelbrot, viewport_for_points, MandelbrotViewport,
        };
        use runtime_core::project_registry::MapComponent;
        let duration = self.project()?.project().duration_seconds;
        let start = input["start_seconds"].as_f64().unwrap_or(0.0);
        let end = input["end_seconds"].as_f64().unwrap_or(duration);
        let points = input["points"].as_u64().unwrap_or(129);
        if !start.is_finite()
            || !end.is_finite()
            || start < 0.0
            || end < start
            || end > duration
            || !(2..=4096).contains(&points)
        {
            return Err("invalid trace range or point count".into());
        }
        let requested_viewport: Option<MandelbrotViewport> = input
            .get("viewport")
            .filter(|v| !v.is_null())
            .map(|v| serde_json::from_value(v.clone()))
            .transpose()
            .map_err(|e| e.to_string())?;
        if let Some(viewport) = &requested_viewport {
            viewport.validate()?;
        }
        if input.get("c_path").is_some() && input.get("scale_twist_path").is_some() {
            return Err("preview must supply only one Map path representation".into());
        }
        let has_draft = input.get("c_path").is_some() || input.get("scale_twist_path").is_some();
        if let Some(value) = input.get("scale_twist_path") {
            let path: runtime_core::project_scale_twist_path::ScaleTwistPath =
                serde_json::from_value(value.clone())
                    .map_err(|e| format!("invalid Scale/Twist path: {e}"))?;
            if self
                .map_draft
                .as_ref()
                .is_none_or(|d| d.project().instrument.scale_twist_path.as_ref() != Some(&path))
            {
                let mut candidate = self.project()?.project().clone();
                candidate.instrument.scale_twist_path = Some(path);
                candidate.instrument.c_path = None;
                self.map_draft = Some(CompiledProject::compile_reusing(
                    candidate,
                    self.map_draft.as_ref().or(self.compiled.as_ref()),
                )?);
            }
        } else if let Some(value) = input.get("c_path") {
            let path: runtime_core::project_map_path::MapPath =
                serde_json::from_value(value.clone())
                    .map_err(|e| format!("invalid Map path: {e}"))?;
            if self
                .map_draft
                .as_ref()
                .is_none_or(|d| d.project().instrument.c_path.as_ref() != Some(&path))
            {
                let mut candidate = self.project()?.project().clone();
                if candidate.instrument.c_path.is_none() {
                    return Err(
                        "preview a Scale/Twist project using its saved scale_twist_path".into(),
                    );
                }
                candidate.instrument.c_path = Some(path);
                self.map_draft = Some(CompiledProject::compile_reusing(
                    candidate,
                    self.map_draft.as_ref().or(self.compiled.as_ref()),
                )?);
            }
        }
        let compiled = if has_draft {
            self.map_draft.as_ref().ok_or("missing Map draft")?
        } else {
            self.project()?
        };
        let axis = input
            .get("axis")
            .map(|a| serde_json::from_value(a.clone()))
            .transpose()
            .map_err(|e| e.to_string())?
            .unwrap_or(if compiled.project().instrument.is_scale_twist() {
                MapComponent::Scale
            } else {
                MapComponent::Real
            });
        let path = compiled
            .project()
            .instrument
            .map_path()?
            .ok_or("project uses legacy Cartesian c authoring")?;
        let nodes = project_nodes(compiled.project(), compiled.transport(), axis)?;
        let handles = project_handles(compiled.project(), compiled.transport())?;
        let selected: Vec<String> = input
            .get("selected_node_ids")
            .map(|v| serde_json::from_value(v.clone()))
            .transpose()
            .map_err(|e| e.to_string())?
            .unwrap_or_default();
        if selected
            .iter()
            .any(|id| !path.nodes.iter().any(|n| &n.id == id))
        {
            return Err("unknown Map preview node".into());
        }
        let indices: Vec<_> = nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| selected.contains(&n.id))
            .map(|(i, _)| i)
            .collect();
        let first = indices.first().copied().unwrap_or(0).saturating_sub(1);
        let last = (indices.last().copied().unwrap_or(nodes.len() - 1) + 1).min(nodes.len() - 1);
        // A held position still moves under audio. Its popup covers the
        // visible timeline so a constant anchor does not hide later excursions.
        let local_start = if nodes.len() == 1 {
            start
        } else {
            nodes[first].time_seconds
        };
        let local_end = if nodes.len() == 1 {
            end
        } else {
            nodes[last].time_seconds
        };
        let local_frames = self.trace_for(compiled, local_start, local_end, 129)?;
        let mut samples = Vec::with_capacity(local_frames.len());
        let mut positions = Vec::with_capacity(local_frames.len() * 2);
        for frame in &local_frames {
            let time = frame["time_seconds"].as_f64().ok_or("invalid frame time")?;
            let authored = compiled.authored_c(time)?;
            positions.push(authored);
            let resolved = match (
                frame["parameters"]["julia.seed_real"].as_f64(),
                frame["parameters"]["julia.seed_imag"].as_f64(),
            ) {
                (Some(re), Some(im)) => {
                    positions.push([re, im]);
                    Some([re, im])
                }
                _ => None,
            };
            samples.push(json!({"time_seconds":time,"authored":authored,"resolved":resolved}));
        }
        positions.extend(
            handles
                .iter()
                .filter(|h| selected.contains(&h.node_id))
                .map(|h| h.c),
        );
        let viewport = match requested_viewport {
            Some(viewport) => viewport,
            None => viewport_for_points(&positions, 1.6)?,
        };
        let image = if input["include_image"].as_bool().unwrap_or(true) {
            Some(render_mandelbrot(viewport.clone(), 320, 200, 384)?)
        } else {
            None
        };
        let frames = self.trace_for(compiled, start, end, points as usize)?;
        Ok(
            json!({"c_path":path,"scale_twist_path":compiled.project().instrument.scale_twist_path,"nodes":nodes,"handles":handles,"frames":frames,"viewport":viewport,"image":image,
            "samples":samples,"diagnostics":compiled.map_path().map(|p|p.diagnostics())}),
        )
    }
    fn export(&self, path: &Path, fps: u32) -> Result<Value, String> {
        if fps == 0 || fps > 120 {
            return Err("export fps must be in 1..120".into());
        }
        let mut project = self.project()?.project().clone();
        project.workspace = json!({});
        let count = (project.duration_seconds * fps as f64).ceil() as usize;
        if count > 1_000_000 {
            return Err("export exceeds one million frames".into());
        }
        let mut out = BufWriter::new(File::create(path).map_err(|e| e.to_string())?);
        let result = (|| {
            write!(out, "{{\"format\":\"fractalsync-performance\",\"version\":1,\"fps\":{},\"project\":{},\"frames\":[", fps, project.to_json()?).map_err(|e| e.to_string())?;
            for i in 0..count {
                if i != 0 {
                    out.write_all(b",").map_err(|e| e.to_string())?;
                }
                serde_json::to_writer(&mut out, &self.frame(i as f64 / fps as f64)?)
                    .map_err(|e| e.to_string())?;
            }
            out.write_all(b"]}\n").map_err(|e| e.to_string())?;
            out.flush().map_err(|e| e.to_string())?;
            Ok::<_, String>(())
        })();
        drop(out);
        if let Err(error) = result {
            let _ = fs::remove_file(path);
            return Err(error);
        }
        Ok(json!({"frame_count":count,"fps":fps}))
    }
    fn request(&mut self, input: &Value) -> Result<Value, String> {
        let text = |key: &str| {
            input[key]
                .as_str()
                .ok_or_else(|| format!("missing string {key}"))
        };
        let number = |key: &str| {
            input[key]
                .as_f64()
                .ok_or_else(|| format!("missing number {key}"))
        };
        match text("op")? {
            "begin_prepare" => {
                if self.preparation.is_some() {
                    return Err("audio preparation is already in progress".into());
                }
                self.project()?;
                self.preparation = Some(PreparationCheckpoint {
                    compiled: self.compiled.clone(),
                    audio: self.audio.clone(),
                    map_draft: self.map_draft.clone(),
                });
                Ok(json!({"ok": true}))
            }
            "commit_prepare" => {
                if self.preparation.take().is_none() {
                    return Err("no audio preparation is in progress".into());
                }
                Ok(json!({"ok": true}))
            }
            "abort_prepare" => {
                let checkpoint = self
                    .preparation
                    .take()
                    .ok_or("no audio preparation is in progress")?;
                self.compiled = checkpoint.compiled;
                self.audio = checkpoint.audio;
                self.map_draft = checkpoint.map_draft;
                self.landmark_atlas.get_mut().clear();
                Ok(json!({"ok": true}))
            }
            "new" => self.load(Project::new(
                text("id")?,
                text("title")?,
                number("duration_seconds")?,
            )?),
            "load" => self.load(runtime_core::project::parse_value(
                input["project"].clone(),
            )?),
            "read" => Ok(
                serde_json::to_value(read_project(Path::new(text("path")?))?)
                    .map_err(|e| e.to_string())?,
            ),
            "frame" => self.frame(number("time_seconds")?),
            "document" => {
                serde_json::to_value(self.project()?.project()).map_err(|e| e.to_string())
            }
            "landmark_authoring" => self.landmark_authoring(input),
            "registry" => serde_json::to_value(self.project()?.project().registry())
                .map_err(|e| e.to_string()),
            "map_authoring" => {
                use runtime_core::project_map_authoring::{self, MapEdit};
                let mut args = input.clone();
                let object = args
                    .as_object_mut()
                    .ok_or("invalid Map authoring request")?;
                object.remove("op");
                object.remove("request_id");
                let edit: MapEdit =
                    serde_json::from_value(args).map_err(|e| format!("invalid Map edit: {e}"))?;
                if matches!(edit, MapEdit::Inspect { .. }) {
                    return project_map_authoring::view(self.project()?, edit.axis());
                }
                let candidate = project_map_authoring::edit(self.project()?, &edit)?;
                let result = project_map_authoring::view(&candidate, edit.axis())?;
                self.map_draft = Some(candidate);
                Ok(result)
            }
            "map_preview" => self.map_preview(input),
            "bezier_authoring" => {
                use runtime_core::project_bezier_authoring::{self, BezierEdit};
                let id = text("authored_id")?;
                let mut args = input.clone();
                let object = args
                    .as_object_mut()
                    .ok_or("invalid Bézier authoring request")?;
                for key in [
                    "op",
                    "request_id",
                    "authored_id",
                    "start_seconds",
                    "end_seconds",
                    "points",
                    "bounds",
                ] {
                    object.remove(key);
                }
                let edit: BezierEdit = serde_json::from_value(args)
                    .map_err(|e| format!("invalid Bézier edit: {e}"))?;
                let bounds = input
                    .get("bounds")
                    .map(|v| {
                        serde_json::from_value(v.clone())
                            .map_err(|e| format!("invalid Bézier bounds: {e}"))
                    })
                    .transpose()?;
                let candidate = project_bezier_authoring::edit(self.project()?, id, &edit, bounds)?;
                let mut result = project_bezier_authoring::view(&candidate, id)?;
                if input.get("start_seconds").is_some()
                    || input.get("end_seconds").is_some()
                    || input.get("points").is_some()
                {
                    let frames = self.trace_for(
                        &candidate,
                        number("start_seconds")?,
                        number("end_seconds")?,
                        input["points"].as_u64().ok_or("missing points")? as usize,
                    )?;
                    result["frames"] = json!(frames);
                }
                // A draft is returned for review; the ordinary revision-checked
                // update remains the only installation/undo transaction.
                Ok(result)
            }
            "transport" => {
                let transport = self.project()?.transport();
                let position = if input.get("quarter_notes").is_some() {
                    transport.position_at_quarter_notes(number("quarter_notes")?)?
                } else {
                    transport.position_at_seconds(number("time_seconds")?)?
                };
                serde_json::to_value(position).map_err(|e| e.to_string())
            }
            "authoring" => {
                let compiled = self.project()?;
                let (authored, bounds) =
                    compiled.project().authored_control(text("authored_id")?)?;
                let result = match input["action"].as_str().unwrap_or("inspect") {
                    "inspect" => {
                        return Ok(
                            json!({"nodes":runtime_core::project_authoring::project_nodes(&authored,compiled.transport())?}),
                        )
                    }
                    "convert" => runtime_core::project_authoring::to_spline(
                        &authored,
                        &bounds,
                        compiled.project().duration_seconds,
                        compiled.transport(),
                        serde_json::from_value(input["clock"].clone())
                            .map_err(|e| e.to_string())?,
                        serde_json::from_value(input["coordinate"].clone())
                            .map_err(|e| e.to_string())?,
                        serde_json::from_value(input["continuation"].clone())
                            .map_err(|e| e.to_string())?,
                        text("id_prefix")?,
                    )?,
                    "insert" => runtime_core::project_authoring::insert_node(
                        &authored,
                        &bounds,
                        compiled.project().duration_seconds,
                        compiled.transport(),
                        text("node_id")?,
                        number("time_seconds")?,
                        input
                            .get("physical_value")
                            .map(|_| number("physical_value"))
                            .transpose()?,
                    )?,
                    "move" => runtime_core::project_authoring::edit_projected_nodes(
                        &authored,
                        serde_json::from_value(input["nodes"].clone())
                            .map_err(|e| e.to_string())?,
                        compiled.transport(),
                    )?,
                    _ => return Err("unknown authoring operation".into()),
                };
                runtime_core::project::CompiledAuthored::compile(
                    &result,
                    &bounds,
                    compiled.project().duration_seconds,
                    compiled.transport(),
                )?;
                serde_json::to_value(result).map_err(|e| e.to_string())
            }
            "trace" => {
                let start = number("start_seconds")?;
                let end = number("end_seconds")?;
                let points = input["points"].as_u64().ok_or("missing points")? as usize;
                let frames = self.trace_for(self.project()?, start, end, points)?;
                Ok(json!({"frames":frames}))
            }
            "audio_key" => {
                Ok(json!({"key":Self::binding_key(self.project()?.project(),text("source_id")?)?}))
            }
            "audio" => {
                let source_id = text("source_id")?.to_owned();
                let key = Self::binding_key(self.project()?.project(), &source_id)?;
                let provider = &self
                    .project()?
                    .project()
                    .source_bindings
                    .iter()
                    .find(|b| b.source_id == source_id)
                    .ok_or("unknown source")?
                    .provider;
                let cache = input["cache_path"].as_str().map(Path::new);
                let cached = cache
                    .and_then(|path| read_bounded(path, MAX_AUDIO_CACHE).ok())
                    .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
                    .filter(|v| v["key"].as_str() == Some(&key))
                    .and_then(|v| serde_json::from_value::<PreparedAudio>(v["audio"].clone()).ok())
                    .filter(|a| a.validate_for_provider(provider).is_ok());
                let cache_hit = cached.is_some();
                let prepared = if let Some(audio) = cached {
                    audio
                } else {
                    let bytes = read_bounded(Path::new(text("pcm_path")?), MAX_ASSET)?;
                    if bytes.len() % 4 != 0 {
                        return Err("PCM must contain complete float32 samples".into());
                    }
                    let pcm: Vec<f32> = bytes
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                        .collect();
                    let rate = input["sample_rate"]
                        .as_u64()
                        .filter(|v| *v <= u32::MAX as u64)
                        .ok_or("invalid sample_rate")? as u32;
                    let audio = project_audio::prepare_for_project(
                        &pcm,
                        rate,
                        provider,
                        self.project()?.transport(),
                        self.project()?.project().duration_seconds,
                    )?;
                    if let Some(path) = cache {
                        let bytes = serde_json::to_vec(&json!({"key":key,"audio":audio}))
                            .map_err(|e| e.to_string())?;
                        fs::write(path, bytes).map_err(|e| e.to_string())?;
                    }
                    audio
                };
                let result = json!({"source_id":source_id,"cache_hit":cache_hit,"sample_count":prepared.sample_count(),"duration_seconds":prepared.duration_seconds()});
                // A prepared source may drive geometry. Compile its exact C³
                // reconstruction before committing either cache or performance.
                let project = self.project()?.project().clone();
                let mut audio: Vec<_> = self
                    .matching_audio(self.project()?)
                    .into_iter()
                    .filter(|(id, _)| *id != source_id)
                    .collect();
                audio.push((&source_id, &prepared));
                let compiled = CompiledProject::compile_reusing_with_audio(
                    project,
                    self.compiled.as_ref(),
                    &audio,
                )?;
                self.audio.insert(source_id, (key, prepared));
                self.compiled = Some(compiled);
                self.map_draft = None;
                self.landmark_atlas.get_mut().clear();
                Ok(result)
            }
            "export" => self.export(
                Path::new(text("path")?),
                input["fps"]
                    .as_u64()
                    .unwrap_or(60)
                    .try_into()
                    .map_err(|_| "invalid fps")?,
            ),
            "pack" => {
                pack(
                    self.project()?.project(),
                    Path::new(text("root")?),
                    Path::new(text("path")?),
                )?;
                Ok(json!({"ok":true}))
            }
            "unpack" => Ok(serde_json::to_value(unpack(
                Path::new(text("path")?),
                Path::new(text("root")?),
            )?)
            .map_err(|e| e.to_string())?),
            _ => Err("unknown project operation".into()),
        }
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let mut session = Session::default();
    match args.get(1).map(String::as_str) {
        Some("serve") => {
            let stdin = io::stdin();
            let mut reader = BufReader::new(stdin.lock());
            let stdout = io::stdout();
            let mut writer = BufWriter::new(stdout.lock());
            loop {
                let mut bytes = Vec::new();
                let n = reader.by_ref().take(MAX_DOCUMENT + 1).read_until(b'\n', &mut bytes).map_err(|e|e.to_string())?;
                if n == 0 { break; }
                if n as u64 > MAX_DOCUMENT { return Err("protocol request too large".into()); }
                let input:Result<Value,_> = serde_json::from_slice(&bytes);
                let id = input.as_ref().ok().and_then(|v|v.get("request_id")).cloned().unwrap_or(Value::Null);
                let response = match input.map_err(|e|e.to_string()).and_then(|v| session.request(&v)) { Ok(result)=>json!({"request_id":id,"result":result}),Err(error)=>json!({"request_id":id,"error":error}) };
                serde_json::to_writer(&mut writer,&response).map_err(|e|e.to_string())?;
                writer.write_all(b"\n").map_err(|e|e.to_string())?;
                writer.flush().map_err(|e|e.to_string())?;
            }
            Ok(())
        }
        Some("validate") if args.len()==3 => { let compiled=CompiledProject::compile(read_project(Path::new(&args[2]))?)?; println!("{}: valid native project ({})",compiled.project().title,compiled.project().engine_version); Ok(()) },
        Some("new") if args.len()>=3 => { let p=Project::new(format!("project-{:032x}",rand::random::<u128>()),args.get(3).cloned().unwrap_or_else(||"Untitled".into()),60.0)?; let mut file=File::options().write(true).create_new(true).open(&args[2]).map_err(|e|e.to_string())?; file.write_all(p.to_json()?.as_bytes()).map_err(|e|e.to_string())?; file.sync_all().map_err(|e|e.to_string()) },
        Some("export") if args.len()>=4 => {
            let input=Path::new(&args[2]); let output=Path::new(&args[3]);
            if output.canonicalize().ok()==input.canonicalize().ok() { return Err("export must not overwrite the authored project".into()); }
            session.load(read_project(input)?)?;
            let fps=args.get(4).map(|s|s.parse::<u32>()).transpose().map_err(|e|e.to_string())?.unwrap_or(60);
            let temporary=output.with_extension(format!("{:032x}.tmp",rand::random::<u128>()));
            session.export(&temporary,fps)?;
            if let Err(error)=fs::rename(&temporary,output) { let _=fs::remove_file(&temporary); return Err(error.to_string()); }
            Ok(())
        },
        _ => Err("usage: fractalsync_project serve | validate FILE | new FILE [TITLE] | export FILE OUTPUT [FPS] (authored-only; use the Node host for decoded audio)".into()),
    }
}

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
