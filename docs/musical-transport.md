# Musical transport contract

`runtime_core::musical_transport` defines `musical-transport/1`, independent of
the Player observation and CycleBank. A snapshot is a belief, not a command.
Identity fields and position, tempo and phase can each be unknown. Position is
fractional quarter notes relative to an occurrence; optional meter describes
that location, not a universal grid. Tempo is quarter notes per minute and
phase is a quarter-note fraction. Each confidence is independently in [0, 1];
these values are not yet calibrated probabilities. Predicted cues carry an
occurrence, sample-clock event time and uncertainty in frames.

Event and availability frames share one monotonic sample clock and sample
rate chosen by the caller. Event time describes the estimate; availability is
when it could first be consumed. A new epoch marks a seek, repeat, source reset,
or other intentional discontinuity. Epochs increase even when musical
position goes backwards; occurrence identifiers distinguish repeated sections.
Within an epoch, event timestamps increase. Late, duplicate, invalid and older
epoch packets are rejected. A clock reset needs a new `Belief` as well as an
epoch. Never compare frames from different clocks without conversion.

`Belief` holds the last estimate and exponentially decays its confidence from
event time. It does not extrapolate position during loss. Reacquisition is a
newer accepted snapshot. A consumer must choose a maximum age and confidence
policy appropriate to the action; low confidence can hold or release a visual
parameter, while a cue consumer may defer until an operator explicitly commits
progress. No universal confidence threshold is implied. Physical effects need
independent interlocks and explicit arming, regardless of transport confidence.

`CueProgression` is separate from belief. Its first committed position in an
epoch establishes a baseline without firing skipped cues. Subsequent forward
crossings fire once, and backward corrections do not lower the high-water mark.
For an intentional seek or repeat, start a new epoch and establish a new
baseline. Cue positions must remain stable within an epoch. An occurrence
transition also starts a new epoch.
Do not feed untrusted or stale belief directly into committed progression.

`TransportSource` is the source seam for reference playback, synthetic scripts
and future followers. `ScriptedSource` emits supplied snapshots in delivery
order, allowing fixtures to represent ramps, meter changes, ambiguity, loss,
out-of-order delivery and recovery without a host or a model. It does not
generate a tempo map or simulate a DAW clock. `automation` evaluates a simple
score curve from committed or policy-approved position; it does not change the
sample-clock DSP or Physics timebase. Host adapters must explicitly map their
clocks and define their own scheduling, staleness and discontinuity policies.
