# Lateralus cross-performance evidence

This packet extends the [two-recording pilot](../276-lateralus-pilot.md) with a studio reference and three active live takes. The source catalog records hashes and upload provenance. The studio hash is in its form annotation. The 2007 recording remains in the historical comparisons and is excluded from the active cohort after listener review identified an extended bridge near 5:19.

Across 15 studio vocal landmarks, a linear fit for each live take absorbed a recording offset and an overall tempo difference. Median absolute residuals were 1.04 s for 2002, 1.19 s for Osaka 2006, and 0.94 s for Reno 2012. The corresponding maxima were 2.93, 4.10, and 2.00 s. These are residuals from automatically matched landmarks. Phrase-level timing requires a finer check.

SongFormer matched the studio label at 14, 13, and 11 of the 15 landmarks for 2002, Osaka, and Reno respectively. All four agreed at 10 sites with dynamic time warping and seven with nearby template matching. For Osaka alone, agreement with the studio dropped from 13 to 11 under template matching. Historical agreement with the extended 2007 take was four of 15 under the earlier exploratory alignment.

- [Studio choreography and rehearsal workflow](choreography.md) covers cue marking, transferring cues to other takes, and reviewing audio-synced transitions.
- [Form annotations and review guidance](annotations/README.md) include 52 section entries across four recordings.
- [Fibonacci phrase boundaries](annotations/fibonacci-phrase-boundaries.csv) contain 112 candidate spans. Opening attack candidates use the isolated vocal envelopes. Many other bounds transfer studio lyric cues and assume a nominal eighth-note duration scaled by local alignment. The earlier envelope check had full coverage for 29 of 96 grouped entries, partial coverage for 13, and none for 54. Counts describe the proposed grouping and acoustic verification remains open.
- [Studio landmark comparisons](alignment/studio-phrase-comparison-osaka.csv) retain the two alignments and all predicted labels.
- The four files in distillation/ preserve the SongFormer probability outputs from the reduced 90-second context runs. They are separate from the authored form annotations and intended for offline distillation.

The phrase counts suggest a choreography experiment that rewards the Player for reaching a period-n region during a phrase of n syllables. The supervision would be offline. Held-out performances can test causal recognition and arrival timing, and the Julia render can test whether the effect reads as text painting.
