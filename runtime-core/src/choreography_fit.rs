//! Adaptive fit of sampled authoring curves using the editor's smooth7 rule.
//! Boundaries and caller-provided hold/cut anchors are always retained.
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampleNode {
    pub index: usize,
    pub value: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SmoothFit {
    pub nodes: Vec<SampleNode>,
    pub max_error: f64,
}

fn interpolate(left: SampleNode, right: SampleNode, index: f64) -> Result<f64, &'static str> {
    if left.index >= right.index {
        return Err("fit nodes must be strictly ordered");
    }
    let u = ((index - left.index as f64) / (right.index - left.index) as f64).clamp(0.0, 1.0);
    let progress = u.powi(4) * (35.0 + u * (-84.0 + u * (70.0 - 20.0 * u)));
    let value = left.value + (right.value - left.value) * progress;
    if !value.is_finite() {
        return Err("fit interpolation is nonfinite");
    }
    Ok(value)
}

pub fn sample_smooth_nodes(nodes: &[SampleNode], index: f64) -> Result<f64, &'static str> {
    if nodes.is_empty()
        || !index.is_finite()
        || nodes.iter().any(|n| !n.value.is_finite())
        || nodes.windows(2).any(|w| w[0].index >= w[1].index)
    {
        return Err("invalid fit nodes or sample position");
    }
    if index <= nodes[0].index as f64 {
        return Ok(nodes[0].value);
    }
    let last = nodes[nodes.len() - 1];
    if index >= last.index as f64 {
        return Ok(last.value);
    }
    let right = nodes.partition_point(|node| (node.index as f64) < index);
    interpolate(nodes[right - 1], nodes[right], index)
}

/// Fit every supplied sample to `tolerance`, preserving the first/last
/// samples and all supplied sample offsets as mandatory anchors. Fitting
/// happens within one scene; callers must not bridge cuts between scenes.
pub fn fit_smooth_nodes(
    samples: &[f64],
    anchors: &[usize],
    tolerance: f64,
) -> Result<SmoothFit, &'static str> {
    if samples.is_empty()
        || samples.iter().any(|x| !x.is_finite())
        || !tolerance.is_finite()
        || tolerance < 0.0
        || anchors.iter().any(|&index| index >= samples.len())
    {
        return Err("invalid samples, anchors or tolerance");
    }
    let mut selected: BTreeSet<usize> = anchors.iter().copied().collect();
    selected.insert(0);
    selected.insert(samples.len() - 1);
    let seed: Vec<_> = selected.iter().copied().collect();
    let mut segments: Vec<_> = seed.windows(2).map(|w| (w[0], w[1])).collect();
    while let Some((left, right)) = segments.pop() {
        if right <= left + 1 {
            continue;
        }
        let a = SampleNode {
            index: left,
            value: samples[left],
        };
        let b = SampleNode {
            index: right,
            value: samples[right],
        };
        let mut worst = 0.0;
        let mut split = None;
        for i in (left + 1)..right {
            let error = (interpolate(a, b, i as f64)? - samples[i]).abs();
            if error > worst {
                worst = error;
                split = Some(i);
            }
        }
        if worst > tolerance {
            let index = split.ok_or("fit could not find a split")?;
            selected.insert(index);
            segments.push((left, index));
            segments.push((index, right));
        }
    }
    let nodes: Vec<_> = selected
        .into_iter()
        .map(|index| SampleNode {
            index,
            value: samples[index],
        })
        .collect();
    let mut max_error = 0.0_f64;
    for (i, expected) in samples.iter().enumerate() {
        max_error = max_error.max((sample_smooth_nodes(&nodes, i as f64)? - expected).abs());
    }
    Ok(SmoothFit { nodes, max_error })
}
