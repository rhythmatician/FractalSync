//! Explicit, discrete palette mode schedules and historical frame-clock warps.
//!
//! A score can use known studio cue/onset times as schedule boundaries. This
//! module does not identify songs or estimate those boundaries from live audio.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PaletteModeEvent {
    pub first_frame: u64,
    pub mode: u8,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PaletteClockWarp {
    pub start_seconds: f64,
    pub end_seconds: f64,
    pub delay_seconds: f64,
}

/// Evaluate a time-ordered, nonempty event schedule at an exact score frame.
/// A warp samples the discrete original schedule at the lower source frame.
/// Invalid schedules, clocks, and warps return `None` rather than guessing.
pub fn palette_mode_at_frame(
    events: &[PaletteModeEvent],
    frame: u64,
    fps: f64,
    warp: Option<PaletteClockWarp>,
) -> Option<u8> {
    if !fps.is_finite() || fps <= 0. || events.first()?.first_frame != 0
        || events.windows(2).any(|pair| pair[0].first_frame >= pair[1].first_frame)
    {
        return None;
    }
    let mut source_frame = frame;
    if let Some(w) = warp {
        if !w.start_seconds.is_finite() || !w.end_seconds.is_finite()
            || !w.delay_seconds.is_finite() || w.start_seconds < 0.
            || w.end_seconds <= w.start_seconds || w.delay_seconds < 0.
            || w.delay_seconds > w.start_seconds
        {
            return None;
        }
        let t = frame as f64 / fps;
        if t >= w.start_seconds && t < w.end_seconds {
            let u = ((t - w.start_seconds) / (w.end_seconds - w.start_seconds)).clamp(0., 1.);
            let easing = u.powi(4) * (35. + u * (-84. + u * (70. - 20. * u)));
            source_frame = ((t - easing * w.delay_seconds) * fps).floor() as u64;
        }
    }
    let next = events.partition_point(|event| event.first_frame <= source_frame);
    Some(events[next - 1].mode)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chooses_discrete_values_and_warps_only_the_specified_interval() {
        let events = [PaletteModeEvent { first_frame: 0, mode: 0 },
                      PaletteModeEvent { first_frame: 120, mode: 4 }];
        let warp = PaletteClockWarp { start_seconds: 1., end_seconds: 3., delay_seconds: 1. };
        assert_eq!(palette_mode_at_frame(&events, 120, 60., Some(warp)), Some(0));
        assert_eq!(palette_mode_at_frame(&events, 180, 60., Some(warp)), Some(4));
        assert_eq!(palette_mode_at_frame(&events, 120, 60., None), Some(4));
    }

    #[test]
    fn rejects_invalid_input_instead_of_silently_selecting_a_mode() {
        let events = [PaletteModeEvent { first_frame: 0, mode: 0 },
                      PaletteModeEvent { first_frame: 0, mode: 4 }];
        assert_eq!(palette_mode_at_frame(&events, 0, 60., None), None);
        assert_eq!(palette_mode_at_frame(&events[..1], 0, f64::NAN, None), None);
        let warp = PaletteClockWarp { start_seconds: 1., end_seconds: 3., delay_seconds: 2. };
        assert_eq!(palette_mode_at_frame(&events[..1], 0, 60., Some(warp)), None);
    }

    #[test]
    fn recovered_studio_schedule_matches_all_approved_mode_intervals() {
        let original = [(0,0),(5931,1),(6009,2),(6326,3),(7443,0),(10139,4),
                        (10721,1),(10791,2),(11108,3),(12213,0),(16303,4),(17340,0)];
        let expected = [(0,0),(5931,1),(6009,2),(6326,3),(7443,0),(10198,4),
                        (10721,1),(10791,2),(11108,3),(12213,0),(16303,4),(17340,0)];
        let events: Vec<_> = original.into_iter().map(|(first_frame, mode)|
            PaletteModeEvent { first_frame, mode }).collect();
        let warp = Some(PaletteClockWarp { start_seconds: 166.2, end_seconds: 170.8, delay_seconds: 1. });
        for frame in 0..33856 {
            let correct = expected.iter().rev().find(|(start, _)| *start <= frame).unwrap().1;
            assert_eq!(palette_mode_at_frame(&events, frame, 60., warp), Some(correct), "frame {frame}");
        }
    }
}
