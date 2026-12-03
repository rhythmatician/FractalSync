//! Pure per-pixel and per-tap controls for the historical rehearsal echo.
//! Browser frame storage and compositing are intentionally outside this seam.

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EchoTap {
    pub scale: f64,
    pub opacity: f64,
}

fn smooth(value: f64) -> f64 {
    let x = value.clamp(0., 1.);
    x * x * (3. - 2. * x)
}

/// Return the historical transform for a past bucket. Bucket zero is the
/// current frame and ages over ten are no longer drawn.
pub fn rehearsal_echo_tap(skipped_buckets: u32) -> Option<EchoTap> {
    if !(1..=10).contains(&skipped_buckets) {
        return None;
    }
    let age = skipped_buckets.min(4) as i32;
    Some(EchoTap {
        scale: 1.14_f64.powi(age),
        opacity: 0.72_f64.powi(age) * 0.78 * smooth((11. - skipped_buckets as f64) / 7.),
    })
}

/// Luminance-key opacity before canvas 8-bit quantization. Inputs are sRGB
/// channel values in [0,1]; reject invalid inputs to avoid masking bad data.
pub fn rehearsal_echo_key(rgb: [f64; 3]) -> Option<f64> {
    if rgb.iter().any(|x| !x.is_finite() || !(0. ..=1.).contains(x)) {
        return None;
    }
    let luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
    Some(smooth((luma - 0.41) / 0.30))
}

/// Apply the historical luminance key to packed RGBA bytes. Rust and
/// Uint8ClampedArray both round halfway cases to the nearest even integer.
pub fn rehearsal_echo_key_rgba(pixels: &mut [u8]) -> bool {
    if pixels.len() % 4 != 0 {
        return false;
    }
    for pixel in pixels.chunks_exact_mut(4) {
        // Preserve the browser's operation order, including the division
        // after the weighted byte sum, for byte-for-byte clamped parity.
        let luma = (0.2126 * pixel[0] as f64 + 0.7152 * pixel[1] as f64
            + 0.0722 * pixel[2] as f64) / 255.;
        let alpha = smooth((luma - 0.41) / 0.30) * 255.;
        pixel[3] = alpha.round_ties_even() as u8;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reproduces_historical_tap_ages_and_expiry() {
        assert_eq!(rehearsal_echo_tap(0), None);
        assert_eq!(rehearsal_echo_tap(11), None);
        let first = rehearsal_echo_tap(1).unwrap();
        assert!((first.scale - 1.14).abs() < 1e-15);
        assert!((first.opacity - 0.5616).abs() < 1e-15);
        let fourth = rehearsal_echo_tap(4).unwrap();
        let tenth = rehearsal_echo_tap(10).unwrap();
        assert_eq!(fourth.scale, tenth.scale);
        assert!(tenth.opacity < fourth.opacity);
    }

    #[test]
    fn reproduces_key_thresholds_and_rejects_invalid_pixels() {
        assert_eq!(rehearsal_echo_key([0., 0., 0.]), Some(0.));
        assert_eq!(rehearsal_echo_key([1., 1., 1.]), Some(1.));
        assert!((rehearsal_echo_key([0.56, 0.56, 0.56]).unwrap() - 0.5).abs() < 1e-15);
        assert_eq!(rehearsal_echo_key([f64::NAN, 0., 0.]), None);
    }

    #[test]
    fn bulk_key_replaces_alpha_without_changing_color() {
        let mut pixels = [0, 0, 0, 42, 255, 255, 255, 42, 143, 143, 143, 42];
        assert!(rehearsal_echo_key_rgba(&mut pixels));
        assert_eq!(pixels, [0, 0, 0, 0, 255, 255, 255, 255, 143, 143, 143, 128]);
        assert!(!rehearsal_echo_key_rgba(&mut [1, 2, 3]));
    }
}
