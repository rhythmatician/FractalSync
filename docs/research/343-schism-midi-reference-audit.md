# Schism: symbolic reference, alignment ambiguity, and clock hierarchy (#343)

## Research decision

The supplied MIDI and two drum scores provide useful external symbolic references,
but the MIDI cannot be aligned to the recording with one offset or one uniform
time stretch. Its bridge contains ten exact 27-eighth guitar motifs; both scores
specify twelve. An audio motif-period fit and a separately matched drum re-entry
support twelve repeats in the recording under the tested correspondence. Global
chroma alignment alone does not resolve the repeated-phrase ambiguity.

The unchanged native clock trace has a sustained, reference-rate-compatible
eighth clock in the opening. Its late availability is much weaker, particularly
in the heavy outro. Neither earlier competing-model gate establishes a sustained
phrase clock in the five inspected interiors. This is a more specific diagnosis
than scalar onset-prediction loss, but it is not a labeled true/false relationship
benchmark: rate compatibility alone does not certify a musical clock.

Continue with explicit rhythmic hierarchy and mixed-channel evidence before
changing persistence. Keep these implementations as standalone offline research
checks. No production Rust, WASM, feature schema, or Player behavior changes.

Measured outputs, configurations, source hashes, and source-code blob hashes are
in [the numerical summary](../../formal/checks/schism-reference-summary.json).
The score-reading ledger is [schism-score-audit.json](../../formal/checks/schism-score-audit.json).
This extends [the competing-model experiment](343-competing-clock-models.md)
at commit `f135f9fcd261122354e3e29031fb9e92916a5446`.

## Source audit

The inputs are the user-supplied `tool-schism.mid`, `Tool - Schism.pdf`,
`Schism.pdf`, and the same MP3 used for the prior native replay. Their source
hashes identify the exact copies; the recording, PDFs, and MIDI are not committed.

| Source | Identification | Timing claims |
| --- | --- | --- |
| Eight-page PDF | Printed transcription credit Pello López; Drumeo/Musora branding | Quarter = 108; main verse separates 5/8 and 7/8 |
| Four-page PDF | Oscarj's Prog Transcription | Quarter = 115; bridge dotted quarter = 71.34, equivalent quarter = 107.01; main verse consolidates 5/8 + 7/8 as 6/4 |
| MIDI | Type 1, 256 ticks per quarter; eight tracks | 100 BPM initially, 108.500076854 BPM from tick 5175; no later tempo change |

The MIDI contains 5,669 positive note-on events: drums 2,116, guitar 1,222,
electric guitar 719, bass 1,270, voice 233, synthesizer 81, and tubular bells 28.
All notes pair with releases. There are no unmatched releases, same-pitch
unreleased overlaps, or shared note channels across tracks in this file. Note
durations describe key-on to key-off, not sustain or acoustic decay.

The extractor integrates tempo using exact rational arithmetic and retains
integer ticks, raw metadata, effective intervals, and source event indices.
There are 131 raw time-signature events but 130 effective intervals: at tick zero
4/4 is immediately followed by 3/8. These are not 131 measures. The final event
timeline ends 11 ticks before a nominal eight-bar 4/4 boundary, because the file
ends at a note release/EOT; it does not imply an incomplete musical bar.

### A structural bridge discrepancy

The exact guitar onset/pitch/key-duration sequence at ticks 96256–99712 repeats
ten times, ending at tick 130816. Each copy contains one note per eighth, and
the minimum pitch-sequence period among tested periods of 1–54 eighths is 27.
Velocity is excluded from recurrence equality. Synth and bell entries support
the same segmentation: eight repeated synth patterns and seven bell patterns
end with the tenth guitar motif.

The next 32 eighths, ticks 130816–134912, contain two identical 16-eighth
extensions. Their first nine eighths also match the start of the preceding
motif. Consequently the long 9/8 metadata span through tick 131968 totals
279 eighths: **270 from the ten motifs, then nine from the extension**. Counting
the 31 nominal 9/8 bars would conflate a meter label and a phrase boundary.

Both rendered drum scores instead specify twelve 27-eighth core groups,
followed by the same 32-eighth extension:

| Region | López | Oscarj | Eighth units |
| --- | --- | --- | ---: |
| Bridge core | pp. 4–5, mm. 108–155; twelve groups of 6/8 + 6/8 + 6/8 + 9/8 | p. 3, mm. 59–70; twelve-bar multirest in 27/8, labeled 3(6/8) + 9/8 | 324 |
| Extension through pickup | p. 5, mm. 156–161 | p. 3, mm. 71–72; two 8/4 bars | 32 |
| Final verse | pp. 6–7, mm. 185–200 | pp. 3–4, mm. 87–94 | 96 |
| First outro | p. 7, mm. 201–204 | p. 4, mm. 95–98 | 32 |
| Heavy outro | p. 8, mm. 205–208 | p. 4, mm. 99–102 | 32 |

The core difference is 54 eighths, or 14.930865 seconds at the MIDI tempo.
This source discrepancy does not identify which repeated copies are absent
relative to the recording. Preceding fills/rests also differ: the last drum hit
to the selected bridge entry spans nine eighths in López, ten in Oscarj, and
eleven in the MIDI. That boundary is not an exact shared anchor.

### The final verse describes an additive pattern

The selected MIDI interval, ticks 157312–169600, contains eight 12-eighth
cycles. Drum pitch 45 occurs at eighth offsets 0, 2, 5, 7, and 9 in every cycle.
Its cyclic spacings are 2, 3, 2, 2, 3, corresponding to

    (2 + 3) + (2 + 2 + 3).

Pitch 35 is denser: 26 onsets per cycle. It must not be described as only the
five accent locations. Seven cycles contain 31 drum events and the last contains
37. All 208 distinct onset ticks lie within 2/3 MIDI tick of the third-eighth
grid. The maximum discrepancy is 1.440 ms at this tempo, consistent with the
integer-tick representation of thirds. It is not evidence of clock detuning.

These are sequential unequal accent groups within a repeating phrase. They
do not assert two simultaneous uniform oscillators in a 5:7 relation. The
printed triplet groups in the first outro have double beams, so their grid is
sixteenth-note triplets, three within an eighth. The heavy outro also uses the
sixteenth-triplet lattice, with changes and fills at the ending.

## Alignment checks and explicit abstention

### Global candidate paths

The offline reference extractor uses 22,050 Hz diagnostic PCM, 8,192-sample
STFT chroma features, and 100 ms alignment frames. These are labeling aids,
not replacements for canonical runtime features. Four feature configurations
are crossed with two endpoint policies: all eight combinations are retained.
The configurations vary bass weighting, pitch range, and sustain/attack
weighting. Endpoints either consume all audio or allow up to four seconds of
unused tail with a declared charge.

Monotone dynamic time warping uses steps (1,1), (1,0), and (0,1), with explicit
gap penalties. The row-prefix implementation is checked against a scalar
float64 recurrence and its reconstructed path cost. Float64 accumulation was
required to avoid float32 row-sum error.

The candidates agree to about one 100 ms frame in the opening and pre-bridge
windows. They disagree by approximately 7.7 seconds in the repeated bridge,
3.6 seconds in the final verse, and 4.1 seconds near the ending. Changing the
endpoint can move the path by a whole repeated unit. An affine slope of exactly
one and zero residual in a terminal candidate can be a diagonal-path artifact.
It is not evidence of exact performance timing. **Medians across these competing
paths are diagnostic only and are not accepted reference timestamps.**

### Competing bridge counts and a separate transient check

For each count 10, 11, 12, and 13, repeat the actual MIDI guitar motif and append
its actual 32-eighth extension. Fit the same audio window, 209–313 seconds,
with the same two continuous parameters: start in 208–218 seconds and quarter
tempo in 75–140 BPM. General chroma supplies the fit. Bass-range chroma is a
separate feature check from the same recording, not independent statistical
replication. Neither PDF count nor a drum timestamp enters these fits.

An initial objective assigned uniform chroma outside model support. It rewarded
ending the modeled passage early and pushed every candidate toward 140 BPM.
That failure is preserved in the numerical artifacts. The revised objective
subtracts each frame's pitch-class mean and normalizes its contrast, with zero
contrast outside support. The change was exploratory, after inspecting the
failure; it was not a preregistered model comparison.

| Core repeats | General contrast cost, velocity weighted | Bass check cost | Predicted first drum pickup |
| ---: | ---: | ---: | ---: |
| 10 | 0.896653 | 1.070967 | 297.091750 s |
| 11 | **0.886813** | 1.070862 | 304.730957 s |
| 12 | 0.888587 | 1.080099 | **312.307044 s** |
| 13 | 0.892178 | 1.084530 | 319.927901 s |

Chroma alone slightly prefers eleven repeats. The bass check is poor and does
not validate twelve. These losses are not calibrated log likelihoods or model
probabilities. A separate periodic-template fit over 216–296 seconds estimates a 7.600719 s
period, equivalent to quarter = 106.568872 BPM. The periodic template omits the
ending boundary from its model; the interval is not assumed to be core-only
under every repeat-count alternative. The binary-template sensitivity
variant gives 7.599671 s and 106.583562 BPM.

The separate transient check uses short-window spectral novelty and explicit
MIDI percussion pitch groups. It searches an affine correspondence for the
drum re-entry, retains twelve separated candidate peaks, and repeats the search
on the first and second halves. The whole window and first half both place the
first pickup near **312.18 s**. The second half has an offset alias near 311.38 s;
its repetitive pattern alone cannot fix the entry. The distinctive entry
sequence and its stronger whole-window objective support the 312.18 s candidate.

Comparing this transient match with the count-model pickup predictions supports twelve
core repeats: prediction error about 0.13 s, compared with about 7.45 s for the
nearest alternative. This conclusion is conditional on the supplied motif,
extension, start bounds, and selected structural correspondence. It does not
establish a unique mapping of the individual repeated copies. No corrected
full-song MIDI or beat-by-beat ground-truth alignment is claimed.

## Reference-guided rate audit

Rather than force the uncertain global paths into labels, evaluate five fixed
passage interiors. They were selected from source and audio inspection before
examining native rate-coverage results. The work is exploratory on this song,
not independent generalization evidence.

Estimate local quarter rate from spectral novelty peaks in four bands
(180–500, 500–2,000, 2,000–6,000, and 6,000–10,000 Hz), using supplied harmonic
orders 2 and 6 and a quarter-rate prior of 1.72–1.98 Hz. Preserve complete
spectral curves, competing local maxima, half-power widths, and separate
half-window checks. Zero padding interpolates spectral peaks; it does not
create new resolution. The 35–180 Hz band is retained as a separate check.

The median whole-window rate is the nominal reference. Sensitivity is the
maximum relative departure among its eight band/harmonic estimates and the
two half-window medians, with a 1% floor. All five intervals use that floor.
The bands share events; this is **not a calibrated confidence interval**.
The quarter scale and narrow prior are supplied by the reference, so the
procedure does not discover meter or reject half/double-tempo interpretations.

| Audio interval | Approximate local quarter rate | Reference phrase |
| --- | ---: | --- |
| 28–40 s | 108.09 BPM | Twelve eighths |
| 362–372 s | 111.76 BPM | Twelve eighths |
| 374–384 s | 114.22 BPM | Twelve eighths |
| 387–393 s | 112.72 BPM | Four quarters |
| 396–402.5 s | 113.58 BPM | Four quarters |

If q is quarter rate, compare phrase q/6 or q/4 as appropriate, quarter q,
eighth 2q, and the late sixteenth-triplet grid 6q. The coarser every-other-point
grid 3q is also retained as a candidate, not a claim that every listed level has
an audible accent or an independent oscillator. Absolute beat/bar phase remains
unverified. Same-ID phase statistics remove an arbitrary fitted constant and
measure only steadiness relative to the retrospective average rate.

### Representation limits

The unchanged default native bank spans **0.0625–8 Hz**
(`runtime-core/src/cycle_bank.rs`, `CycleBankConfig::default`). The preceding
single-mode forecasting eligibility additionally required **0.5–6 Hz**.

- The twelve-eighth phrase near 0.30–0.32 Hz is inside the native bank's range,
  but outside the preceding single-mode forecast pool. Removing that cutoff
  would make such modes eligible; it would not create them. No direct
  phrase-rate mode appears in the selected opening or final-verse interiors.
- The late 6q grid near 11.2–11.4 Hz is outside the native representation.
  Its absence is structurally guaranteed. A model can still describe that
  waveform using harmonics of a slower phase; the finding does not require
  making every subdivision a separately tracked mode.
- Quarter, eighth, and 3q are inside the native range. Their weak late
  continuity cannot be explained solely by the 8 Hz upper bound.

## Assessment of the unchanged clocks

The input is exactly the earlier 18,988-tick native trace, SHA-256
`fd4a1779f34ec07e620325212586d9c73d1dd3b0db68172a435d80fa3ec075c5`.
Its recording hash must equal the reference's recording hash, or assessment
fails. Neither native modes nor the persistent/gated estimators receive score
labels, rates, or acoustic-reference features.

For direct native modes, require a current observation and confidence at least
0.15, with no extra frequency cutoff. Score the old eligible pool separately.
At each tick, any candidate within a declared relative tolerance counts as rate
availability. Report both any-ID runs and uninterrupted runs of the same ID.
This is a retrospective upper bound on selectable candidates, not an online
selector's accuracy.

| Interior | Ticks | Native eighth coverage, ±2% | Native eighth coverage, ±5% | Longest same-ID run, ±5% |
| --- | ---: | ---: | ---: | ---: |
| Opening | 562 | 100.0% | 100.0% | 11.989 s |
| Final verse early | 469 | 44.1% | 89.8% | 5.717 s |
| Final verse late | 468 | 6.2% | 19.0% | 0.512 s |
| Outro | 281 | 32.7% | 78.6% | 1.280 s |
| Heavy outro | 305 | 4.9% | 16.4% | 0.149 s |

The ±1% reference-rate sensitivity gives a heavy-outro ±5% availability bracket
of 34–62 out of 305 ticks (11.1–20.3%). The nominal result is 50/305. Even its
longest same-ID run is shorter than one eighth period, approximately 0.264 s.
The target shifted down by 10% has 48.5% coverage, exceeding nominal coverage.
By contrast, the opening eighth target has continuous coverage and almost no
coverage at the fixed ±10% and ±20% offsets. The output also preserves 128 fixed
log-uniform target-rate controls. Those frequencies may carry other real musical
structure; they are coverage diagnostics, not known false clocks or a null
distribution for a significance test.

At ±5%, direct quarter-rate coverage is 0%, 15.4%, 27.4%, 3.9%, and 17.4%
across the same windows. Late 3q-grid coverage is 13.9%, 20.1%, 4.6%, and 4.9%,
with longest same-ID runs of 0.235, 0.555, 0.213, and 0.064 s. The complete
table, all sensitivities, and phase-run diagnostics are in the numerical result.

### Persistent clocks and competing gates

Rerun the unchanged persistent tracker and the reference and colored
likelihood-only gates from the previous increment. Both gated replays reproduce
the archived accepted hypothesis IDs at **every one of 18,988 ticks**. They
retain 34 and 3,050 song ticks respectively, exactly as before.

| Opening phrase-rate compatibility, ±5% | Matching ticks / 562 | Longest rate-compatible run |
| --- | ---: | ---: |
| Ungated persistent | 151 (26.9%) | 0.917 s |
| Reference gate | 0 | 0 |
| Colored likelihood only | 51 (9.1%) | 0.725 s |

The ungated compatible rates arise from integer combinations of constituent
modes, including orders 5:3, 4:5, 2:3, and 5:2. They do not require a direct
0.30 Hz native mode. Their uninterrupted rate-compatible runs within this window are shorter than
a full approximately 3.33 s phrase, and some observations are coasts. They are phrase-rate-compatible
hypotheses, not validated phrase clocks. A zero result from the reference gate
therefore cannot be counted as a demonstrated false rejection of a true phrase.

Both gates emit zero clocks in all four late interiors. The ungated tracker
has twelve available ticks in the selected first-outro window, none matching
the scored reference roles; it has none in the other three late interiors.
The colored gate's additional opening availability must be interpreted with
its preceding detuning false acceptances. This increment supplies no evidence
for loosening that gate or lengthening persistence.

## Verification, reproduction, and next model boundary

Twenty-nine standalone checks passed. They cover exact tempo integration, metadata collisions,
note pairing, malformed MIDI, quantized thirds, repeat/extension boundaries,
scalar-versus-vector DTW, endpoint selection, analytic affine/onset and spectral
fixtures, bridge interpolation and analytic rate recovery, hash mismatch,
identity/epoch/gap segmentation, phase gauge, and sensitivity bookkeeping.
These mechanics checks do not prove that an acoustic interpretation is correct.
The final CLI rerun reproduces all measured rows. Existing gate IDs are checked
against the previous full-rate evidence archives.

Runtime environment: Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, mido 1.3.3;
optional figures use Matplotlib 3.10.8. Activate the project environment and
install `formal/checks/requirements.txt`. Let `SCHISM_MIDI`, `SCHISM_AUDIO`,
`SCHISM_OUT`, and `SCHISM_PRIOR` point to the supplied sources, output directory,
and extracted preceding research archive:

```sh
python formal/checks/build_schism_midi_reference.py "$SCHISM_MIDI" \
  "$SCHISM_OUT/schism-midi-reference.json" --summary "$SCHISM_OUT/schism-midi-summary.json" \
  --pattern-start 157312 --pattern-end 169600 --bridge-start 96256 --bridge-period-eighths 27
python formal/checks/align_schism_reference.py "$SCHISM_OUT/schism-midi-reference.json" \
  "$SCHISM_AUDIO" "$SCHISM_OUT"
python formal/checks/check_schism_onset_correspondence.py "$SCHISM_OUT/schism-midi-reference.json" \
  "$SCHISM_OUT/audio-reference-features.npz" "$SCHISM_OUT/local-onset-correspondence.json"
python formal/checks/verify_schism_bridge_repetitions.py "$SCHISM_OUT/schism-midi-reference.json" \
  "$SCHISM_OUT/audio-reference-features.npz" "$SCHISM_OUT/bridge-repeat-comparison.json"
python formal/checks/build_schism_evaluation_reference.py "$SCHISM_OUT/audio-reference-features.npz" \
  "$SCHISM_OUT/evaluation-reference.json" "$SCHISM_OUT/reference-rate-spectra.npz"
python formal/checks/evaluate_schism_reference_clocks.py "$SCHISM_PRIOR/schism-fullrate.jsonl.gz" \
  "$SCHISM_OUT/evaluation-reference.json" "$SCHISM_OUT/reference-clock-diagnostics.json" \
  --competing-gates --gate-archive-directory "$SCHISM_PRIOR/results"
cp formal/checks/schism-score-audit.json "$SCHISM_OUT/score-audit.json"
python formal/checks/summarize_schism_reference.py "$SCHISM_OUT" \
  "$SCHISM_OUT/schism-reference-summary.json" --figures "$SCHISM_OUT/figures"
python formal/checks/test_schism_midi_reference.py
python formal/checks/test_schism_alignment.py
python formal/checks/test_schism_reference_clocks.py
```

The original audio and decoded PCM are not needed to rerun clock assessment
once the native trace and reference JSON are available. Full symbolic events,
candidate alignment paths, acoustic reference arrays, spectra, and exploratory
failures are retained separately. Compact findings and executable sources are
committed. Hosted CI status is separate from these executed research checks.

The next model should distinguish at least an individual pulse, a periodic
accent pattern on that pulse, a phrase cycle, and genuinely independent
constituent trajectories. A periodic 12-eighth pattern with unequal accents is
a valid competitor to an additional uniform oscillator. Use the MIDI to construct
controlled mixtures with known timing, while withholding role labels from the
estimator. Compare alternate rate scales and motif counts explicitly. Retain
canonical multiband evidence when testing real-audio waveform models. The current
reference audit supports that experimental design; it does not yet implement an
unknown-role mixed-channel model, a calibrated validity posterior, or production
beat/meter inference.
