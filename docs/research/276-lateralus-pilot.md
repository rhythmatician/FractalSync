# Cross-performance Lateralus pilot

An informal two-recording probe for [#275](https://github.com/rhythmatician/FractalSync/issues/275), [#276](https://github.com/rhythmatician/FractalSync/issues/276), and [#277](https://github.com/rhythmatician/FractalSync/issues/277) found a concrete failure in a whole-recording alignment. An extended spoken introduction in one recording was forced into the other's musical timeline. The resulting SongFormer agreement percentages are not accuracy evidence. The probe did not build a corpus, validate a consensus algorithm, identify meter, or test a Player.

## Inputs and provenance

The source uploaders identify the recordings as live Lateralus performances; dates and completeness have not been independently checked. Times below are relative to the downloaded audio, including any spoken introduction and audience sound.

| Upload | Uploader description | WAV duration | WAV SHA-256 |
| --- | --- | ---: | --- |
| [WvFEq7-V8Ms](https://www.youtube.com/watch?v=WvFEq7-V8Ms) | ToolArchive, final 2002 concert | 851.99 s | `9b2fde58ba1c5367c05e232ebfc57c3ae6cf2992954496759a91672705c0db3b` |
| [oIf87y71ecw](https://www.youtube.com/watch?v=oIf87y71ecw) | Tool live REMASTERED, 2007 | 868.76 s | `3883d67198c75bad8ad6ab420e0078672db8f5f470793bacef2beaceabe26792` |

The local WAVs were decoded as 48 kHz stereo. Recordings, stems and transcript text are not included in the repository. These two recordings alone do not establish permissions for redistribution or training. The source URLs and hashes identify the copies used, not a rights determination. Two additional Schism and two Stinkfist uploads were collected locally but were not included in this analysis; their performance dates and completeness also need verification.

## What was tried

- Chroma features from the mixes were averaged into two-second bins, then aligned with unconstrained global dynamic time warping (DTW). The algorithm had no way to mark introductions or other material unmatched and no independently reviewed landmarks.
- A local SongFormer fork at `b07ea9e9ef00fe67e86fb7503160bbb9a591dcfb` used the checkpoint with SHA-256 `87f17bfbed37014c6af4314abd9eb6971a94e3a95e9fc70f9e5ee33bdacb487b`. The normal 420-second context was reduced to 90 seconds to limit CPU memory. A temporary stitching correction used the last covered frame instead of the sum of overlapping chunk lengths; this is not the original full-context inference. Temporary compatibility changes and other model dependencies were not fully versioned. These outputs are exploratory and not a reproducible release baseline.
- Demucs 4.0.1 `htdemucs` produced drums, bass, vocals and an `other` stem. Separation used CPU, seven-second internal windows, 25% overlap and zero random shifts. Two-second RMS windows were normalized separately for each stem to its own 95th percentile. These are relative activity measurements, not calibrated probabilities of an instrument being present. `other` is not an isolated guitar stem.
- A small Whisper `base.en` probe examined selected separated-vocal excerpts. Its voice-activity detector missed a selected sung passage in the 2002 recording; a second pass without that detector still produced unreliable words. One model on two live recordings cannot establish that vocal or phonetic supervision will fail.

## Observations

The 2002 upload begins with an extended spoken introduction; the speech probe identified speech in approximately the first 115 seconds. In the 2002 recording around 6:16–6:22 and the 2007 recording around 3:32–3:40, the drum and vocal stems are strong relative to their own distributions while bass and other stems are much quieter. Bass rises around 6:24 and 3:44 respectively, with the other stem increasing later. SongFormer labels the beginning of both regions `verse`. This resembles the listener-provided description of a drums-and-vocals opening followed by bass and guitar, but stem bleed and the broad `other` category prevent confirmation of individual instruments. The probe did not establish that the two regions contain the same lyric phrase.

The initial global chroma DTW mapped approximately 6:20 in the 2002 recording to approximately 2:20 in the 2007 recording. The mapped 2002 interval has prominent vocal-stem activity, while the 2007 interval has very little. This is a warning sign rather than a manually verified correspondence error, but it is sufficient reason not to treat the earlier boundary or label agreement percentages as cross-performance accuracy. Repeated passages, different recording lead-ins, and forced global coverage can all confound the alignment.

The listener described the verses as 5/8, the chorus as a 7+8+9 eighth-note cycle, a 6/8 bridge with a five-pulse drum pattern, and an ending possibly in 6/4 or 3/2. These are musical hypotheses supplied by the listener; this probe did not verify the meters or disambiguate the ending. They do not prescribe visual actions.

## Next checks

1. Preserve source identity, exact preprocessing, teacher and checkpoint versions, timestamp support, rights, and duplicate groups in #275. Where available, collect at least three or four genuinely distinct performances per composition as a practical pilot target, without making that a prerequisite for the single- and two-performance fallbacks.
2. In #276, test partial alignment on synthetic tempo warps and inserted or deleted non-song material with known correspondence. Then compare real performances against an independently reviewed landmark subset, reporting matched coverage, error, and abstention. Compare mix and separated-stem features without assuming a missing match is a negative annotation.
3. Compare multi-performance agreement with single-reference transfer and each unmodified teacher. A majority is evidence, not ground truth: the same model can repeat an error, and an uncommon arrangement may be correct. Keep minority predictions and hold out the evaluated performance from consensus and tuning.
4. In #277, assess vocal-phrase activity, recurrence, and syllabic or phonetic cues incrementally against their contribution to alignment or causal anticipation. Keep transcription optional and report missing or unreliable evidence.

All teacher and stem processing here is offline. Neither this pilot nor its findings add lyrics, stems, song identity, canonical position, or future audio to runtime observations. These research directions do not block baseline RL.

Follow-up evidence for the studio and three active live takes is in the [Lateralus cross-performance packet](lateralus/README.md).
