# Brightness handoff provenance

Run `python scripts/lateralus/audit_brightness_handoffs.py` to report sampled value changes and one-sided slopes in automation, Drive, and total brightness at each annotated section boundary. `REVIEW` flags are prompts to inspect the source, not failed assertions: section markers are tags, and neither changes nor continuity are assumed. The numerical checks in `check_all_brightness_components.py` remain the separate exact-score parity gate.

For the verse, pre-chorus, chorus, solo, and outro transitions, the component evidence now applies the generator's original blend weights to incoming and outgoing base and signal contributions. Previous smoothed signals explicitly held by the original generator are identified as held. At 4:49 the bridge fades the preceding composite, including its held audio components, rather than replacing those contributions with an authored step.

At 6:12 the recovered generator switches from the held bridge composite to a view whose outgoing brightness includes live low-band RMS. The automation and Drive components change at that handoff while their total remains continuous. That source change is preserved and should not be hidden by calling a sampled audio value authored automation.

At the instrumental-chorus entrance, the preceding swell's crossfade weight itself comes from the mid-band audio. The current evidence retains its audio-dependent transition contribution; its displayed automation baseline changes at the entrance. A more expressive layered model is needed to represent an audio-controlled blend of authored baselines without mislabeling the blend as either purely authored or an independent signal. Sampled changes at other section tags may similarly reflect actual audio or authored behavior and need source review before editing.

The analysis describes the historical studio bake and is fingerprinted to its score and band evidence; it is not evidence of causal live audio behavior.
