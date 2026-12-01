# Visible verse palette presentation

The rehearsal page replaces the normal palette filter during each verse with
an SVG color transfer: first desaturate in sRGB, then apply a four-point
piecewise-linear table independently to red, green, and blue. Its tables
blend black to white, then red, then yellow using nested, clamped cubic
smoothsteps. This is presentation applied after rendering; the stored score's
palette index and phase alone do not reproduce it.

The original four RGB tables and the five timing boundaries for each verse
are in `verse-palette-source.json`, captured from the SHA-256-bound full-HD
archived rehearsal page. `verify_verse_palette_source.mjs` independently
reconstructs the nested operation and compares every table value, rounded as
the page does to four decimals, against both the archived and active page
functions over all 3,004 studio verse frames. This verifies the parameters
sent to SVG; it is not a pixel-level browser or GPU parity test.

The filter is selected by the exact `Verse 1` / `Verse 2` cue labels; it is
not active in the adjacent cues, where the page selects the scored palette
filter. Consequently, moving a transition time is not enough to move the
filter-selection boundary. A source-backed editable implementation needs
both the timed transfer parameters and explicit activation/handoff semantics.
Shared evaluation belongs in Rust under ADR 0001; the page's SVG adapter is
browser presentation. Migrating the operation must preserve table rounding
and composition order, and must validate actual rendered colors separately.
