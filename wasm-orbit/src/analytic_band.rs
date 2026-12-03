//! Optional transport for the Rust-owned analytic-band experiment.
//!
//! This module is absent unless `experimental-analytic-band` is enabled.
//! Sample identities stay exact JavaScript `bigint`s in both directions.

use runtime_core::analytic_band::{
    AnalyticBand as RustAnalyticBand, AnalyticBandConfig, ANALYTIC_BAND_VERSION,
};
use serde::Serialize;
use wasm_bindgen::prelude::*;

fn serialize<T: Serialize + ?Sized>(value: &T) -> Result<JsValue, JsValue> {
    value
        .serialize(
            &serde_wasm_bindgen::Serializer::new()
                .serialize_large_number_types_as_bigints(true)
                .serialize_missing_as_null(true),
        )
        .map_err(|error| JsValue::from_str(&error.to_string()))
}

fn parse_config(json: &str) -> Result<AnalyticBandConfig, JsValue> {
    serde_json::from_str(json).map_err(|error| JsValue::from_str(&error.to_string()))
}

/// Stateful native-rate analytic band. All filtering, clocks and validity
/// decisions delegate to `runtime_core::analytic_band`.
#[wasm_bindgen]
pub struct AnalyticBand {
    inner: RustAnalyticBand,
}

#[wasm_bindgen]
impl AnalyticBand {
    /// Parse coefficients and settings, then validate them in Rust.
    #[wasm_bindgen(constructor)]
    pub fn new(config_json: &str) -> Result<AnalyticBand, JsValue> {
        RustAnalyticBand::new(parse_config(config_json)?)
            .map(|inner| Self { inner })
            .map_err(|error| JsValue::from_str(&error.to_string()))
    }

    #[wasm_bindgen(getter)]
    pub fn version(&self) -> String {
        ANALYTIC_BAND_VERSION.to_owned()
    }

    /// Feed one source block. JavaScript copies the PCM into WASM memory;
    /// returned sample indices, epochs and phase origins are `bigint`s.
    /// Invalid integer transport values are rejected before state mutation.
    #[wasm_bindgen(unchecked_return_type = "AnalyticBandSample[]")]
    pub fn ingest(
        &mut self,
        samples: &[f64],
        source_rate: f64,
        #[wasm_bindgen(unchecked_param_type = "bigint")] source_start: JsValue,
    ) -> Result<JsValue, JsValue> {
        // Direct u32/u64 wasm ABI parameters coerce or wrap invalid JS input.
        // Check the transport values before narrowing them to Rust integers.
        if !source_rate.is_finite()
            || source_rate.fract() != 0.0
            || !(0.0..=f64::from(u32::MAX)).contains(&source_rate)
        {
            return Err(JsValue::from_str("source_rate must be a u32 integer"));
        }
        let source_start = u64::try_from(source_start)
            .map_err(|_| JsValue::from_str("source_start must be a bigint in the u64 range"))?;
        let output = self
            .inner
            .ingest(samples, source_rate as u32, source_start)
            .map_err(|error| JsValue::from_str(&error.to_string()))?;
        serialize(&output)
    }

    /// Clear temporal state and advance the Rust-owned epoch.
    pub fn reset(&mut self) -> Result<(), JsValue> {
        self.inner
            .reset()
            .map_err(|error| JsValue::from_str(&error.to_string()))
    }

    /// Validate a new configuration before replacing the current one.
    /// Successful reconfiguration clears history and advances the epoch.
    pub fn reconfigure(&mut self, config_json: &str) -> Result<(), JsValue> {
        self.inner
            .reconfigure(parse_config(config_json)?)
            .map_err(|error| JsValue::from_str(&error.to_string()))
    }

    #[wasm_bindgen(unchecked_return_type = "AnalyticBandConfig")]
    pub fn config(&self) -> Result<JsValue, JsValue> {
        serialize(self.inner.config())
    }

    #[wasm_bindgen(unchecked_return_type = "AnalyticBandDiagnostics")]
    pub fn diagnostics(&self) -> Result<JsValue, JsValue> {
        serialize(&self.inner.diagnostics())
    }
}

// Wire types live beside their Rust binding, never in a separate frontend
// schema. The compiled-WASM replay checks these exact serialized records.
#[wasm_bindgen(typescript_custom_section)]
const ANALYTIC_BAND_TYPES: &str = r#"
export interface AnalyticSosSection {
    b: [number, number, number];
    a: [number, number, number];
}

export type AnalyticBandKernel =
    | { kind: "fir"; taps: number[] }
    | { kind: "sos"; sections: AnalyticSosSection[]; warmup_samples: number };

export interface AnalyticBandConfig {
    source_sample_rate: number;
    center_hz: number;
    decimation: number;
    decimation_phase: number;
    min_magnitude: number;
    kernel: AnalyticBandKernel;
}

export interface AnalyticBandSample {
    source_sample_index: bigint;
    stream_epoch: bigint;
    phase_origin_source_frame: bigint;
    re: number;
    im: number;
    history_ready: boolean;
    phase_valid: boolean;
}

export type AnalyticBandDelay =
    | { kind: "constant"; samples: number }
    | { kind: "frequency_dependent" };

export interface AnalyticBandDiagnostics {
    version: string;
    source_sample_rate: number;
    output_sample_rate_hz: number;
    stream_epoch: bigint;
    phase_origin_source_frame: bigint | null;
    next_source_frame: bigint | null;
    samples_since_reset: bigint;
    startup_samples: bigint;
    delay: AnalyticBandDelay;
    faulted: boolean;
}
"#;
