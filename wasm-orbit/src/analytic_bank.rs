//! Optional binding for the Rust-owned acoustic/modulation bank pipeline.

use runtime_core::analytic_bank::{
    AnalyticBank as RustAnalyticBank, AnalyticBankConfig, ANALYTIC_BANK_VERSION,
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

fn parse_config(json: &str) -> Result<AnalyticBankConfig, JsValue> {
    serde_json::from_str(json).map_err(|error| JsValue::from_str(&error.to_string()))
}

/// The complete opt-in Rust bank, including recursive envelope handling.
/// JavaScript only transports PCM, configuration and result records.
#[wasm_bindgen]
pub struct AnalyticBank {
    inner: RustAnalyticBank,
}

#[wasm_bindgen]
impl AnalyticBank {
    #[wasm_bindgen(constructor)]
    pub fn new(config_json: &str) -> Result<AnalyticBank, JsValue> {
        RustAnalyticBank::new(parse_config(config_json)?)
            .map(|inner| Self { inner })
            .map_err(|error| JsValue::from_str(&error.to_string()))
    }

    #[wasm_bindgen(getter)]
    pub fn version(&self) -> String {
        ANALYTIC_BANK_VERSION.to_owned()
    }

    /// Ingest one source block through every acoustic and modulation channel.
    /// All returned sample identities use the root PCM clock and exact bigints.
    #[wasm_bindgen(unchecked_return_type = "AnalyticBankOutput")]
    pub fn ingest(
        &mut self,
        samples: &[f64],
        source_rate: f64,
        #[wasm_bindgen(unchecked_param_type = "bigint")] source_start: JsValue,
    ) -> Result<JsValue, JsValue> {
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

    pub fn reset(&mut self) -> Result<(), JsValue> {
        self.inner
            .reset()
            .map_err(|error| JsValue::from_str(&error.to_string()))
    }

    pub fn reconfigure(&mut self, config_json: &str) -> Result<(), JsValue> {
        self.inner
            .reconfigure(parse_config(config_json)?)
            .map_err(|error| JsValue::from_str(&error.to_string()))
    }

    #[wasm_bindgen(unchecked_return_type = "AnalyticBankConfig")]
    pub fn config(&self) -> Result<JsValue, JsValue> {
        serialize(self.inner.config())
    }

    #[wasm_bindgen(unchecked_return_type = "AnalyticBankDiagnostics")]
    pub fn diagnostics(&self) -> Result<JsValue, JsValue> {
        serialize(&self.inner.diagnostics())
    }
}

#[wasm_bindgen(typescript_custom_section)]
const ANALYTIC_BANK_TYPES: &str = r#"
export interface AnalyticBankChannelConfig {
    acoustic: AnalyticBandConfig;
    /** Canonical V2 configuration; constructor also accepts legacy object/null JSON. */
    modulation: AnalyticBandConfig[];
}

export interface AnalyticBankConfig {
    source_sample_rate: number;
    channels: AnalyticBankChannelConfig[];
}

export interface AnalyticBankChannelOutput {
    /** Source sample indices and phase origins are on the root PCM clock. */
    acoustic: AnalyticBandSample[];
    /** Source sample indices and phase origins are on the root PCM clock. */
    /** One sample vector per configured child, including empty vectors. */
    modulation: AnalyticBandSample[][];
}

export interface AnalyticBankOutput {
    stream_epoch: bigint;
    channels: AnalyticBankChannelOutput[];
}

export interface AnalyticBankChannelDiagnostics {
    acoustic: AnalyticBandDiagnostics;
    /** Diagnostic-only metadata on this child's envelope-input clock. */
    modulation_on_envelope_clock: AnalyticBandDiagnostics[];
}

export interface AnalyticBankDiagnostics {
    version: string;
    source_sample_rate: number;
    stream_epoch: bigint;
    phase_origin_source_frame: bigint | null;
    next_source_frame: bigint | null;
    faulted: boolean;
    channels: AnalyticBankChannelDiagnostics[];
}
"#;
