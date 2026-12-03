//! Known-cue comparison of isolated and combined band-driven offsets.
use num_complex::Complex64;
use runtime_core::model_io::fixed_point_effect_headings;
use serde_json::{json, Value};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [input, output] = args.as_slice() else {
        return Err("expected input and output paths".into());
    };
    let sections: Vec<Value> = serde_json::from_slice(&std::fs::read(input)?)?;
    let anchor = Complex64::new(-0.745, 0.113);
    let [sx, sy, rx, ry] = fixed_point_effect_headings(anchor).ok_or("invalid effect headings")?;
    let (scale, rotation) = (Complex64::new(sx, sy), Complex64::new(rx, ry));
    let mut rows = Vec::new();
    for section in sections {
        let levels: Vec<[f64; 2]> = serde_json::from_value(section["levels"].clone())?;
        let frames: Vec<_> = levels
            .iter()
            .enumerate()
            .map(|(i, &[low, high])| {
                let seed = |c: Complex64| [c.re, c.im];
                let cyan = scale * (0.0012 * low);
                let magenta = rotation * (0.0012 * high);
                json!({"seconds":i as f64 * 1024.0/48000.0,"low":low,"high":high,
                "scale":seed(anchor+cyan),"turn":seed(anchor+magenta),
                "combined":seed(anchor+cyan+magenta)})
            })
            .collect();
        rows.push(json!({"label":section["label"],"start":section["start"],"frames":frames,
            "correlation":section["correlation"],"crossover_correlation":section["crossover_correlation"]}));
    }
    std::fs::write(output, serde_json::to_vec_pretty(&rows)?)?;
    Ok(())
}
