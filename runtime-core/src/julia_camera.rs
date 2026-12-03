//! Authored Julia camera, independent of the Player's motion controls.
use crate::julia_landmark::{Confidence, Mode, Tracker, TrackingError, View};
use num_complex::Complex64;
use serde::Deserialize;

pub const SPAN: f64 = 2.7;

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Command {
    Lock,
    Unlock,
    View { zoom: f64, rotation: f64 },
    Retarget { center: [f64; 2], ticks: u32 },
}

#[derive(Clone, Debug, Deserialize)]
pub struct ReplayTick {
    pub parameter: [f64; 2],
    pub commands: Vec<Command>,
}

/// Rebuild a camera from authored commands and recorded parameters, one tick at a time.
pub fn replay(ticks: &[ReplayTick], height: u32) -> Result<Vec<Snapshot>, TrackingError> {
    let mut camera = Camera::default();
    let mut snapshots = Vec::with_capacity(ticks.len());
    for tick in ticks {
        let c = Complex64::new(tick.parameter[0], tick.parameter[1]);
        for command in &tick.commands {
            match command {
                Command::Lock => camera.lock(c, height)?,
                Command::Unlock => camera.unlock(),
                Command::View { zoom, rotation } => camera.set_view(*zoom, *rotation)?,
                Command::Retarget { center, ticks } => {
                    if let Some(tracker) = &mut camera.tracker {
                        let view = View::new(height, camera.zoom, SPAN)
                            .ok_or(TrackingError::InvalidNumber)?;
                        tracker.update(c, Mode::Synchronous, view)?;
                    }
                    camera.retarget(Complex64::new(center[0], center[1]), *ticks)?
                }
            }
        }
        snapshots.push(camera.snapshot(c, height)?);
    }
    Ok(snapshots)
}

/// Intended landmark position in the renderer's bottom-left pixel coordinates.
pub fn landmark_pixel(snapshot: &Snapshot, width: u32, height: u32) -> [f64; 2] {
    let Some(anchor) = snapshot.anchor else {
        return [f64::NAN; 2];
    };
    let rotated = (anchor - snapshot.center) * Complex64::from_polar(1.0, snapshot.rotation);
    let scale = f64::from(width.min(height)) * snapshot.zoom / SPAN;
    [
        f64::from(width) / 2.0 + rotated.re * scale,
        f64::from(height) / 2.0 + rotated.im * scale,
    ]
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Snapshot {
    pub parameter: Complex64,
    pub center: Complex64,
    pub zoom: f64,
    pub rotation: f64,
    pub tracking: Option<(f64, Confidence)>,
    pub anchor: Option<Complex64>,
}

#[derive(Clone, Debug)]
pub struct Camera {
    center: Complex64,
    offset: Complex64,
    target_offset: Complex64,
    remaining: u32,
    zoom: f64,
    rotation: f64,
    tracker: Option<Tracker>,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            center: Complex64::new(0.0, 0.0),
            offset: Complex64::new(0.0, 0.0),
            target_offset: Complex64::new(0.0, 0.0),
            remaining: 0,
            zoom: 1.0,
            rotation: 0.0,
            tracker: None,
        }
    }
}

impl Camera {
    pub fn lock(&mut self, c: Complex64, height: u32) -> Result<(), TrackingError> {
        if self.tracker.is_some() {
            return Ok(());
        }
        let mut tracker = Tracker::new()?;
        let view = View::new(height, self.zoom, SPAN).ok_or(TrackingError::InvalidNumber)?;
        let frame = tracker.update(c, Mode::Synchronous, view)?;
        self.offset = self.center - frame.anchor;
        self.target_offset = self.offset;
        self.remaining = 0;
        self.tracker = Some(tracker);
        Ok(())
    }

    pub fn unlock(&mut self) {
        self.tracker = None;
        self.remaining = 0;
    }

    pub fn set_view(&mut self, zoom: f64, rotation: f64) -> Result<(), TrackingError> {
        if !zoom.is_finite() || zoom < 1e-6 || !rotation.is_finite() {
            return Err(TrackingError::InvalidNumber);
        }
        self.zoom = zoom;
        self.rotation = rotation;
        Ok(())
    }

    /// Move the camera center to a world-coordinate target over explicit ticks.
    pub fn retarget(&mut self, target: Complex64, ticks: u32) -> Result<(), TrackingError> {
        if !target.re.is_finite() || !target.im.is_finite() {
            return Err(TrackingError::InvalidNumber);
        }
        self.target_offset = if let Some(tracker) = &self.tracker {
            target - tracker.frame().anchor
        } else {
            target
        };
        self.remaining = ticks.max(1);
        Ok(())
    }

    pub fn snapshot(&mut self, c: Complex64, height: u32) -> Result<Snapshot, TrackingError> {
        if !c.re.is_finite() || !c.im.is_finite() {
            return Err(TrackingError::InvalidNumber);
        }
        let tracking = if let Some(tracker) = &mut self.tracker {
            let view = View::new(height, self.zoom, SPAN).ok_or(TrackingError::InvalidNumber)?;
            let frame = tracker.update(c, Mode::Synchronous, view)?;
            if self.remaining > 0 {
                self.offset += (self.target_offset - self.offset) / f64::from(self.remaining);
                self.remaining -= 1;
            }
            self.center = frame.anchor + self.offset;
            Some((frame.error_pixels, frame.confidence))
        } else {
            if self.remaining > 0 {
                self.center += (self.target_offset - self.center) / f64::from(self.remaining);
                self.remaining -= 1;
            }
            None
        };
        Ok(Snapshot {
            parameter: c,
            center: self.center,
            zoom: self.zoom,
            rotation: self.rotation,
            tracking,
            anchor: self.tracker.as_ref().map(|tracker| tracker.frame().anchor),
        })
    }
}
