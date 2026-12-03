# Cross-section early static-camera zoom nodes

Two original 1.35× holds cross song-section markers: 98.85–150.75 s
(Verse 1 through pre-chorus) and 169.9667–203.5333 s (Post-chorus 1
through Verse 2). Camera rotation is exactly zero in both spans. The source
recovery verifies 3,115 and 2,015 approved frames respectively. Endpoints
are the actual last held samples before the following transitions.

Fixed-endpoint interior nodes edit physical zoom with piecewise quintic C2
interpolation in log zoom. Independent SciPy trials match within 2e-12,
and the unchanged curves are bit-exact. The nodes are new authoring choices,
not historical decisions. The runtime rejects overlapping zoom or changed
rotation in the edited span, and requires zoom of at least 0.01×. Caller
binds the source and approved score; frozen footage/export remain separate.
