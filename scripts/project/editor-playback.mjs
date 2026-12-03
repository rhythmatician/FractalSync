// Browser transport only. Rust owns the project, curves, routing, camera and
// every sampled parameter. Never interpolate a frame or advance Physics here.
//
// A preview epoch identifies one installed revision and uninterrupted
// transport interval. Keep at most one HTTP evaluation in flight and one
// latest waiting request. A seek/edit/pause invalidates even an in-flight
// response; slow valid playback samples may be shown in order within an epoch.
export function createPreviewSampler({ fetchFrame, present, refuse }) {
  let epoch = 0, active = null, waiting = null;

  function invalidate() {
    epoch++;
    if (waiting) waiting.finish(false);
    waiting = null;
  }

  function drain() {
    if (active || !waiting) return;
    const task = active = waiting;
    waiting = null;
    void (async () => {
      let accepted = false;
      try {
        const frame = await fetchFrame(task.request);
        if (task.epoch !== epoch) return;
        if (!frame || frame.time_seconds !== task.request.time_seconds)
          throw Error('Preview response does not match the requested song time.');
        present(frame, task.request);
        accepted = true;
      } catch (error) {
        if (task.epoch === epoch) refuse(error, task.request);
      } finally {
        task.finish(accepted);
        active = null;
        drain();
      }
    })();
  }

  function sample(revision, time_seconds) {
    if (!Number.isFinite(time_seconds) || time_seconds < 0)
      return Promise.resolve(false);
    const matches = task => task?.epoch === epoch
      && task.request.revision === revision
      && task.request.time_seconds === time_seconds;
    if (matches(waiting)) return waiting.promise;
    // A request for the in-flight instant supersedes a queued later instant.
    if (matches(active)) {
      if (waiting) waiting.finish(false);
      waiting = null;
      return active.promise;
    }
    if (waiting) waiting.finish(false);
    let finish;
    const promise = new Promise(resolve => { finish = resolve; });
    waiting = { epoch, request: { revision, time_seconds }, promise, finish };
    drain();
    return promise;
  }

  return { invalidate, sample };
}

// A playback interval selects its clock once. A stalled media element keeps
// its own time; paused/ended media stops playback rather than silently
// switching to a wall clock. A deliberate seek starts a new interval.
export function readPreviewClock(clock, now, media, duration) {
  if (!clock || !Number.isFinite(duration) || duration <= 0)
    throw Error('Invalid preview clock.');
  const mediaClock = clock.source === 'media';
  const value = mediaClock ? media.currentTime
    : clock.time + Math.max(0, now - clock.now) / 1000;
  if (!Number.isFinite(value)) throw Error('Invalid playback time.');
  const time = Math.max(0, Math.min(duration, value));
  return {
    time,
    stopped: time >= duration || (mediaClock && !!(media.paused || media.ended)),
    mediaEnded: mediaClock && !!media.ended && time < duration,
  };
}
