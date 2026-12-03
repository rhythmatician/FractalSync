# Lateralus live-recording probe

Two downloaded live recordings, identified by their source upload titles as 2002 and 2007, were analyzed offline. The recordings and generated files are temporary local research artifacts.

The user describes the verses as 5/8, with drums and vocals first and bass and guitar entering later; a chorus cycle of 7+8+9 eighth notes; a bridge in 6/8 with a five-pulse drum pattern; and an ending possibly in 6/4 or 3/2. These are user-supplied musical hypotheses. This probe does not independently determine meter or phrase counts.

Demucs htdemucs separated each recording into drums, bass, vocals, and an `other` stem. Each two-second window in `stems/*-levels.csv` reports RMS in dB relative to that stem's 95th-percentile RMS over the same recording. These relative values are not calibrated instrument-presence probabilities. Stem leakage, crowd noise, and errors can affect them; `other` is not an isolated guitar track.

- The 2002 file contains an extended spoken introduction. A small Whisper model transcribed speech in approximately its first 115 seconds. These speech-recognition results are approximate, not a verified transcript.
- At approximately 6:16–6:22 in the 2002 file, the drum and vocal stems are prominent relative to their own distributions, while the bass and other stems are much quieter. Bass rises around 6:24 and the other stem rises thereafter. SongFormer labels the beginning of this region verse.
- At approximately 3:32–3:40 in the 2007 file, the same broad pattern appears. Bass rises around 3:44 and the other stem grows later; SongFormer labels the beginning verse. The probe does not establish that the two regions contain the same lyric phrase.
- Earlier full-track chroma DTW mapped the vocal passage at approximately 6:20 in the 2002 file to around 2:20 in the 2007 file, where the vocal stem is very quiet. That mismatch calls its alignment into question. Previous cross-performance SongFormer agreement percentages should not be treated as reliable structural accuracy.
- A small speech model found part of the first verse in the 2007 vocal stem but produced transcription errors. Its voice activity detector entirely skipped the selected 2002 vocal passage, and a second pass without that detector also produced unreliable words. This is not evidence that phonetic or syllable labels are ready to use.

Original downloaded sources, SongFormer outputs, two-second stem levels, and a visualization remain under this ignored `tmp/lateralus-live` directory. The separator was Demucs 4.0.1, htdemucs, CPU, 7-second internal splits, 25% overlap, and zero random shifts. The SongFormer runs used 90-second windows rather than the original 420-second context and required a stitching correction; section outputs are experimental.
