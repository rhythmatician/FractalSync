// Presentation and authored-event edits only. Rust owns tempo integration,
// musical position, bar numbering and score-clock continuity validation.
export function renderTransportEditor(container, {
  project, transact, el, field, numericInput, selectInput,
}) {
  const previous = container.querySelector('details');
  const wasOpen = previous?.open ?? false;
  const remembered = name => container.querySelector(`[data-transport-input="${name}"]`)?.value;
  const drafts = {
    tempoPosition: remembered('tempo-position') ?? '4',
    tempoValue: remembered('tempo-value') ?? '120',
    meterPosition: remembered('meter-position') ?? '4',
    meterNumerator: remembered('meter-numerator') ?? '4',
    meterDenominator: remembered('meter-denominator') ?? '4',
  };
  container.replaceChildren();
  if (!project.transport) return;

  const details = el('details', { className: 'instrument-settings', open: wasOpen }, [
    el('summary', { text: 'Musical time map' }),
    el('p', { className: 'hint', text: 'Positions are quarter notes from project start. Tempo uses quarter notes per minute.' }),
  ]);
  const sort = events => events.sort((a, b) => a.quarter_notes - b.quarter_notes);
  const update = (kind, index, key, value) => void transact(candidate => {
    const events = candidate.transport[kind];
    if (!events[index]) throw new Error('This transport event no longer exists.');
    if (index === 0 && key === 'quarter_notes') throw new Error('The first transport event starts at quarter note zero.');
    events[index][key] = value;
    sort(events);
  }, kind === 'tempo_changes' ? 'Tempo map updated' : 'Meter map updated');
  const remove = (kind, index) => void transact(candidate => {
    const events = candidate.transport[kind];
    if (index === 0 || events.length <= 1) throw new Error('Keep the transport event at quarter note zero.');
    if (!events[index]) throw new Error('This transport event no longer exists.');
    events.splice(index, 1);
  }, kind === 'tempo_changes' ? 'Tempo event removed' : 'Meter event removed');
  const eventHeading = (caption, kind, index) => el('div', { className: 'section-heading' }, [
    el('span', { text: caption }),
    el('button', {
      type: 'button', className: 'small secondary', text: 'Remove', disabled: index === 0,
      title: index === 0 ? 'The first event defines the project start' : `Remove ${caption.toLowerCase()}`,
      'aria-label': `Remove ${caption.toLowerCase()}`,
      onClick: () => remove(kind, index),
    }),
  ]);
  const positionField = (event, kind, index) => field('Quarter-note position', numericInput(
    event.quarter_notes, value => update(kind, index, 'quarter_notes', value),
    { min: 0, disabled: index === 0, 'aria-label': `${kind === 'tempo_changes' ? 'Tempo' : 'Meter'} ${index + 1} quarter-note position` },
  ));

  details.append(el('h3', { text: 'Tempo changes' }));
  for (const [index, event] of project.transport.tempo_changes.entries()) {
    details.append(el('div', {}, [
      eventHeading(`Tempo ${index + 1}`, 'tempo_changes', index),
      el('div', { className: 'field-pair' }, [
        positionField(event, 'tempo_changes', index),
        field('BPM · quarter notes', numericInput(event.quarter_notes_per_minute,
          value => update('tempo_changes', index, 'quarter_notes_per_minute', value),
          { min: 0.000001, 'aria-label': `Tempo ${index + 1} BPM (quarter notes per minute)` })),
      ]),
    ]));
  }
  const tempoPosition = numericInput(drafts.tempoPosition, () => {}, {
    min: 0, 'data-transport-input': 'tempo-position', 'aria-label': 'New tempo quarter-note position',
  });
  const tempoValue = numericInput(drafts.tempoValue, () => {}, {
    min: 0.000001, 'data-transport-input': 'tempo-value', 'aria-label': 'New tempo BPM (quarter notes per minute)',
  });
  details.append(
    el('div', { className: 'field-pair' }, [field('New position · qn', tempoPosition), field('New BPM', tempoValue)]),
    el('button', { type: 'button', className: 'small wide', text: 'Add tempo change', onClick: () => void transact(candidate => {
      candidate.transport.tempo_changes.push({ quarter_notes: Number(tempoPosition.value), quarter_notes_per_minute: Number(tempoValue.value) });
      sort(candidate.transport.tempo_changes);
    }, 'Tempo event added') }),
    el('p', { className: 'hint', text: 'A tempo change inside a moving score curve needs a node with zero velocity, acceleration and jerk. Edits that break continuity are rejected.' }),
  );

  const denominators = Array.from({ length: 16 }, (_, power) => {
    const value = 2 ** power;
    const names = { 1: 'whole', 2: 'half', 4: 'quarter', 8: 'eighth', 16: 'sixteenth' };
    return [String(value), names[value] ? `${value} · ${names[value]}` : String(value)];
  });
  details.append(el('h3', { text: 'Meter changes' }));
  for (const [index, event] of project.transport.meter_changes.entries()) {
    details.append(el('div', {}, [
      eventHeading(`Meter ${index + 1}`, 'meter_changes', index),
      positionField(event, 'meter_changes', index),
      el('div', { className: 'field-pair' }, [
        field('Beats per bar', numericInput(event.beats_per_bar, value => update('meter_changes', index, 'beats_per_bar', value),
          { min: 1, max: 65535, step: 1, 'aria-label': `Meter ${index + 1} beats per bar` })),
        field('Beat denominator', selectInput(denominators, String(event.beat_note), value => update('meter_changes', index, 'beat_note', Number(value)),
          { 'aria-label': `Meter ${index + 1} beat-note denominator` })),
      ]),
    ]));
  }
  const meterPosition = numericInput(drafts.meterPosition, () => {}, {
    min: 0, 'data-transport-input': 'meter-position', 'aria-label': 'New meter quarter-note position',
  });
  const meterNumerator = numericInput(drafts.meterNumerator, () => {}, {
    min: 1, max: 65535, step: 1, 'data-transport-input': 'meter-numerator', 'aria-label': 'New meter beats per bar',
  });
  const meterDenominator = selectInput(denominators, drafts.meterDenominator, () => {}, {
    'data-transport-input': 'meter-denominator', 'aria-label': 'New meter beat-note denominator',
  });
  details.append(
    field('New position · quarter notes', meterPosition),
    el('div', { className: 'field-pair' }, [field('Beats per bar', meterNumerator), field('Beat denominator', meterDenominator)]),
    el('button', { type: 'button', className: 'small wide', text: 'Add meter change', onClick: () => void transact(candidate => {
      candidate.transport.meter_changes.push({ quarter_notes: Number(meterPosition.value), beats_per_bar: Number(meterNumerator.value), beat_note: Number(meterDenominator.value) });
      sort(candidate.transport.meter_changes);
    }, 'Meter event added') }),
    el('p', { className: 'hint', text: 'Meter changes start at whole bar boundaries in the previous meter. Beat numbers use the denominator note value; 6/8 displays six eighth-note beats.' }),
  );
  container.append(details);
}
