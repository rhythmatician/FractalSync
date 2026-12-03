// Browser-only controls for native spline data. Rust owns curve evaluation,
// coordinate/clock conversion, derivative interpretation and bounds validation.
// The logarithms below transform input limits for their displayed coordinate.
export function renderBezierInspector(container, item, context) {
  const { project, nodes, handles, selectedKeys, el, field, numericInput, selectInput,
    editKey, editHandle, deleteKeys, addKey, convertBezier, selectKey } = context;
  const curve = item.authored.bezier;
  container.append(field('Automation clock', selectInput([
    ['song_seconds', 'Song seconds'], ['score_quarter_notes', 'Score quarter notes'],
  ], curve.time_coordinate, clock => convertBezier({ clock }), { 'aria-label': 'Bézier clock' })));
  container.append(el('p', { className: 'hint', text: curve.coordinate === 'natural_log'
    ? 'Bézier control points shape ln(value). The chart uses a logarithmic scale; fields show physical values.'
    : curve.coordinate === 'unwrapped_radians'
      ? 'Bézier control points use unwrapped radians, so rotations can continue through complete turns.'
      : 'Select a node to reveal its Bézier control points. Drag a square freely in time and value to shape the curve.' }));
  const table = el('table', { className: 'node-table' }, [el('thead', {}, [el('tr', {}, [
    el('th', { text: '#' }), el('th', { text: 'Time · s' }), el('th', { text: 'Value' }), el('th', { 'aria-label': 'Remove' }),
  ])])]);
  const body = el('tbody');
  for (const [index, node] of curve.nodes.entries()) {
    const projection = nodes.find(value => value.id === node.id);
    body.append(el('tr', { className: selectedKeys.has(node.id) ? 'selected' : '' }, [
      el('td', {}, [el('button', { text: index + 1, title: node.id, 'aria-label': `Select node ${index + 1}`, 'aria-pressed': String(selectedKeys.has(node.id)), onClick: event => selectKey(node.id, { extend: event.shiftKey || event.ctrlKey || event.metaKey }) })]),
      el('td', {}, [numericInput(projection?.time_seconds ?? '', value => editKey(node.id, 'time', value), { disabled: !projection, min: 0, max: project.duration_seconds, 'aria-label': `Node ${index + 1} time` })]),
      el('td', {}, [numericInput(projection?.physical_value ?? '', value => editKey(node.id, 'value', value), { disabled: !projection, min: item.bounds.min, max: item.bounds.max, 'aria-label': `Node ${index + 1} value` })]),
      el('td', {}, [el('button', { text: '×', title: 'Remove node', disabled: curve.nodes.length <= 1, 'aria-label': `Remove node ${index + 1}`, onClick: () => deleteKeys(new Set([node.id])) })]),
    ]));
  }
  table.append(body);
  container.append(table, el('div', { className: 'node-controls' }, [
    el('button', { className: 'small', text: 'Add at playhead', onClick: addKey }),
    el('button', { className: 'small', text: 'Delete selected', disabled: !selectedKeys.size || selectedKeys.size >= curve.nodes.length, onClick: () => deleteKeys(selectedKeys) }),
  ]));
  const controls = el('section', { className: 'bezier-controls', 'aria-label': 'Bézier control points' }, [el('h3', { text: 'Selected node handles' })]);
  if (!selectedKeys.size) controls.append(el('p', { className: 'hint', text: 'Select a node number or a timeline node. Shift-click selects several nodes.' }));
  for (const handle of handles.filter(value => selectedKeys.has(value.node_id))) {
    const index = curve.nodes.findIndex(node => node.id === handle.node_id);
    controls.append(el('h4', { text: `Node ${index + 1} · ${handle.side}` }), el('div', { className: 'field-pair' }, [
      field('Control time · s', numericInput(handle.time_seconds, time_seconds => editHandle(handle, { time_seconds }), { 'aria-label': `Node ${index + 1} ${handle.side} time` })),
      field('Control value', numericInput(handle.physical_value, physical_value => editHandle(handle, { physical_value }), { 'aria-label': `Node ${index + 1} ${handle.side} value` })),
    ]));
  }
  if (selectedKeys.size) controls.append(el('p', { className: 'hint', text: 'The two sides share a tangent direction and keep independent lengths. Neighboring controls shape the curve; smooth motion through the nodes is compiled automatically.' }));
  container.append(controls);
}

export function renderSplineInspector(container, item, context) {
  const {
    project, selectedKeys, el, field, numericInput, selectInput,
    editKey, deleteKeys, addKey, convertSpline, selectKey, setJet,
    durationInClock,
  } = context;
  const spline = item.authored.spline;
  const scoreClock = spline.time_coordinate === 'score_quarter_notes';
  const logarithmic = spline.coordinate === 'natural_log';
  const angular = spline.coordinate === 'unwrapped_radians';
  const clockUnit = scoreClock ? 'qn' : 's';
  const valueLabel = logarithmic ? 'ln(value)' : angular ? 'Radians' : 'Value';
  const disabled = item.editable === false;
  const coordinateOptions = [['linear', 'Linear value']];
  if (item.bounds.min > 0) coordinateOptions.push(['natural_log', 'Natural log']);
  if (item.unit === 'radians' || angular) coordinateOptions.push(['unwrapped_radians', 'Unwrapped radians']);
  const change = patch => convertSpline({
    clock: spline.time_coordinate,
    coordinate: spline.coordinate,
    continuation: spline.continuation,
    ...patch,
  });

  container.append(
    field('Automation clock', selectInput([
      ['song_seconds', 'Song seconds'],
      ['score_quarter_notes', 'Score quarter notes'],
    ], spline.time_coordinate, clock => change({ clock }), { disabled, 'aria-label': 'Spline clock' })),
    field('Interpolation coordinate', selectInput(coordinateOptions, spline.coordinate,
      coordinate => change({ coordinate }), { disabled, 'aria-label': 'Spline coordinate' })),
    field('Endpoint continuation', selectInput([
      ['hold', 'Hold'],
      ['taylor', 'Taylor'],
    ], spline.continuation, continuation => change({ continuation }),
    { disabled, 'aria-label': 'Spline continuation' })),
    el('p', {
      className: 'hint',
      text: spline.continuation === 'hold'
        ? 'Hold requires zero velocity, acceleration and jerk at the first and last nodes. Interior nodes can continue moving.'
        : 'Taylor continues the endpoint velocity, acceleration and jerk to the project edges. The continuation must stay within this control’s bounds.',
    }),
  );
  if (scoreClock) container.append(el('p', {
    className: 'hint',
    text: 'Time and derivatives use quarter notes. Moving score-clock curves need zero-derivative nodes at tempo changes.',
  }));
  if (logarithmic || angular) container.append(el('p', {
    className: 'hint',
    text: logarithmic
      ? 'Values and derivatives below use ln(value). The timeline and preview display physical values.'
      : 'Angles remain unwrapped so a curve can pass smoothly through ±π and complete multiple turns.',
  }));

  const timeOptions = { min: 0, disabled };
  const limit = scoreClock ? durationInClock : project.duration_seconds;
  if (Number.isFinite(limit)) timeOptions.max = limit;
  const valueOptions = {
    min: logarithmic ? Math.log(item.bounds.min) : item.bounds.min,
    max: logarithmic ? Math.log(item.bounds.max) : item.bounds.max,
    disabled,
  };
  const table = el('table', { className: 'node-table' }, [
    el('thead', {}, [el('tr', {}, [
      el('th', { text: '#' }),
      el('th', { text: `Time · ${clockUnit}` }),
      el('th', { text: valueLabel }),
      el('th', { 'aria-label': 'Remove' }),
    ])]),
  ]);
  const body = el('tbody');
  for (const [index, node] of spline.nodes.entries()) {
    const choose = event => selectKey(node.id, { extend: event.shiftKey || event.ctrlKey || event.metaKey });
    body.append(el('tr', {
      className: selectedKeys.has(node.id) ? 'selected' : '',
      onClick: event => {
        if (event.target.tagName !== 'INPUT' && event.target.tagName !== 'BUTTON') choose(event);
      },
    }, [
      el('td', {}, [el('button', {
        text: index + 1,
        title: node.id,
        'aria-label': `Select node ${index + 1}`,
        'aria-pressed': String(selectedKeys.has(node.id)),
        onClick: choose,
      })]),
      el('td', {}, [numericInput(node.time, value => editKey(node.id, 'time', value), {
        ...timeOptions, 'aria-label': `Node ${index + 1} time`,
      })]),
      el('td', {}, [numericInput(node.value, value => editKey(node.id, 'value', value), {
        ...valueOptions, 'aria-label': `Node ${index + 1} value`,
      })]),
      el('td', {}, [el('button', {
        text: '×', title: 'Remove node',
        disabled: disabled || spline.nodes.length <= 1,
        'aria-label': `Remove node ${index + 1}`,
        onClick: () => deleteKeys(new Set([node.id])),
      })]),
    ]));
  }
  table.append(body);
  const selectedNodes = spline.nodes.filter(node => selectedKeys.has(node.id));
  container.append(table, el('div', { className: 'node-controls' }, [
    el('button', { className: 'small', text: 'Add at playhead', disabled, onClick: () => addKey() }),
    el('button', {
      className: 'small', text: 'Delete selected',
      disabled: disabled || !selectedNodes.length || selectedNodes.length >= spline.nodes.length,
      onClick: () => deleteKeys(new Set(selectedNodes.map(node => node.id))),
    }),
  ]));

  const derivatives = el('section', { className: 'inspector-section' }, [
    el('h3', { text: 'Selected node derivatives' }),
    el('p', {
      className: 'hint',
      text: selectedNodes.length
        ? `Derivatives are of ${logarithmic ? 'ln(value)' : angular ? 'unwrapped radians' : 'the value'}, per ${scoreClock ? 'quarter note' : 'song second'}.`
        : 'Select a node number or a timeline node to edit its velocity, acceleration and jerk. Shift-click to select several nodes.',
    }),
  ]);
  for (const node of selectedNodes) {
    const index = spline.nodes.indexOf(node);
    const heading = el('div', { className: 'section-heading' }, [
      el('h3', { text: `Node ${index + 1}`, title: node.id }),
      el('button', {
        className: 'small', text: 'Zero derivatives', disabled,
        'aria-label': `Zero derivatives for node ${index + 1}`,
        onClick: () => setJet(node.id, [0, 0, 0]),
      }),
    ]);
    const inputs = [
      ['velocity', `Velocity · /${clockUnit}`],
      ['acceleration', `Acceleration · /${clockUnit}²`],
      ['jerk', `Jerk · /${clockUnit}³`],
    ].map(([property, label]) => field(label,
      numericInput(node[property], value => editKey(node.id, property, value), {
        disabled, 'aria-label': `Node ${index + 1} ${property}`,
      })));
    derivatives.append(heading, el('div', { className: 'field-pair' }, inputs));
  }
  derivatives.append(el('p', {
    className: 'hint',
    text: 'Curve bounds are checked between nodes. Reduce derivatives if an edit cannot be validated. Changing the interpolation coordinate changes the curve between nodes.',
  }));
  container.append(derivatives);
}
