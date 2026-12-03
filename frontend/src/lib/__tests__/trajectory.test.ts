import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { ContinuousSeedPath, type WasmTrajectoryScore } from '../trajectory';

const mock = vi.hoisted(() => ({
  initialize: vi.fn(),
  construct: vi.fn(),
  available: true,
}));

vi.mock('../orbitSynthesizer', () => ({
  initOrbitSynth: mock.initialize,
  getWasmModule: () => ({ C3TrajectoryScore: mock.available ? mock.construct : undefined }),
}));

function binding(overrides: Partial<WasmTrajectoryScore> = {}): WasmTrajectoryScore {
  return {
    sample: vi.fn().mockReturnValue(new Float64Array([-10, 0, 2, 3, 4, 5, 6, 7])),
    version: vi.fn().mockReturnValue('test-runtime-version'),
    free: vi.fn(),
    ...overrides,
  };
}

beforeEach(() => {
  vi.clearAllMocks();
  mock.initialize.mockResolvedValue(undefined);
  mock.available = true;
});

describe('ContinuousSeedPath binding adapter', () => {
  it('delegates the complete document and unrounded time to Rust without a frame clock', async () => {
    const wasm = binding();
    mock.construct.mockImplementation(() => wasm);
    const document = '{"version":"runtime-owned-schema","knots":[]}';
    const path = await ContinuousSeedPath.load(document, 1.23456789);
    expect(mock.initialize).toHaveBeenCalledOnce();
    expect(mock.construct).toHaveBeenCalledWith(document);
    expect(wasm.sample).toHaveBeenCalledWith(1.23456789);
    expect(path.version).toBe('test-runtime-version');

    const jet = path.sample(1.23456791);
    expect(wasm.sample).toHaveBeenLastCalledWith(1.23456791);
    expect(Array.from(jet)).toEqual([-10, 0, 2, 3, 4, 5, 6, 7]);
    path.free();
  });

  it('propagates Rust schema and sample-time refusal without a JavaScript fallback', async () => {
    mock.construct.mockImplementationOnce(() => { throw new Error('unsupported trajectory version'); });
    await expect(ContinuousSeedPath.load('invalid', 0)).rejects.toThrow('unsupported trajectory version');
    const wasm = binding({ sample: vi.fn(() => { throw new Error('sample time must be finite'); }) });
    mock.construct.mockImplementationOnce(() => wasm);
    await expect(ContinuousSeedPath.load('{}', NaN)).rejects.toThrow('sample time must be finite');
    expect(wasm.sample).toHaveBeenCalledWith(NaN);
    expect(wasm.free).toHaveBeenCalledOnce();
  });

  it.each([
    new Float64Array([1, 2]),
    new Float64Array([0, 0, 0, 0, 0, 0, Infinity, 0]),
  ])('releases a candidate with a malformed binding result', async jet => {
    const wasm = binding({ sample: vi.fn().mockReturnValue(jet) });
    mock.construct.mockImplementationOnce(() => wasm);
    await expect(ContinuousSeedPath.load('{}', 0)).rejects.toThrow('invalid motion state');
    expect(wasm.free).toHaveBeenCalledOnce();
  });

  it('leaves an existing path usable when its replacement fails validation', async () => {
    const activeBinding = binding();
    const invalidBinding = binding({ sample: vi.fn(() => { throw new Error('invalid candidate'); }) });
    mock.construct.mockImplementationOnce(() => activeBinding).mockImplementationOnce(() => invalidBinding);
    const active = await ContinuousSeedPath.load('{"old":true}', 0);
    await expect(ContinuousSeedPath.load('{"new":true}', 0)).rejects.toThrow('invalid candidate');
    expect(activeBinding.free).not.toHaveBeenCalled();
    expect(active.sample(0.01)[0]).toBe(-10);
    expect(invalidBinding.free).toHaveBeenCalledOnce();
    active.free();
  });

  it('releases at most once and refuses to sample a freed object', async () => {
    const wasm = binding();
    mock.construct.mockImplementationOnce(() => wasm);
    const path = await ContinuousSeedPath.load('{}', 0);
    path.free();
    path.free();
    expect(wasm.free).toHaveBeenCalledOnce();
    expect(() => path.sample(1)).toThrow('has been released');
  });

  it('reports an old WASM bundle without constructing a JavaScript evaluator', async () => {
    mock.available = false;
    await expect(ContinuousSeedPath.load('{}', 0)).rejects.toThrow('Rebuild the WASM bundle');
    expect(mock.construct).not.toHaveBeenCalled();
  });
});

describe('rehearsal DOM with the compiled Rust/WASM evaluator', () => {
  it('auditions fractional-time seed motion, rejects live replacement and restores recorded parameters', async () => {
    const generated = await import('../../wasm/orbit_synth_wasm.js');
    generated.initSync({ module: readFileSync(resolve(__dirname, '../../wasm/orbit_synth_wasm_bg.wasm')) });
    mock.construct.mockImplementation((json: string) => new generated.C3TrajectoryScore(json));
    const sample = vi.spyOn(generated.C3TrajectoryScore.prototype, 'sample');
    const captured = readFileSync(resolve(__dirname, '../../../../scripts/lateralus/rehearsal.html'), 'utf8');
    const adapter = readFileSync(resolve(__dirname, '../../../../scripts/lateralus/trajectory-rehearsal.mjs'), 'utf8');
    const derive = new Function(adapter.replace('export function', 'function') + '\nreturn trajectoryRehearsalPage;')() as (source: string) => string;
    const html = derive(captured);
    expect(captured).not.toContain('continuous-seed-file');
    const trajectory = readFileSync(resolve(__dirname, '../../../../docs/examples/trajectory-seed-demo.json'), 'utf8');
    const parsed = new DOMParser().parseFromString(html, 'text/html');
    document.head.innerHTML = parsed.head.innerHTML;
    document.body.innerHTML = parsed.body.innerHTML;

    const frames = Array.from({ length: 600 }, () => Object.freeze([-0.75, 0, 0.1, -0.2, 1.8, 0.5, 1, 0.8, 0, 0.2]));
    const score = { fps: 60, frames: Object.freeze(frames), cues: [[0, 'Trajectory test']] };
    const unchangedFrames = JSON.stringify(score.frames);
    const audio = document.querySelector<HTMLAudioElement>('audio')!;
    const transport = { paused: true, time: 0.8533333333333334 };
    Object.defineProperty(audio, 'paused', { configurable: true, get: () => transport.paused });
    Object.defineProperty(audio, 'currentTime', { configurable: true, get: () => transport.time });
    vi.spyOn(audio, 'pause').mockImplementation(() => {
      transport.paused = true;
      audio.dispatchEvent(new Event('pause'));
    });
    type Parameters = { juliaSeed: { real: number; imag: number }; viewCenter: { real: number; imag: number }; [key: string]: unknown };
    const renders: Parameters[] = [];
    class Renderer {
      async init(): Promise<void> {}
      renderFrozen(parameters: Parameters): void { renders.push(structuredClone(parameters)); }
    }
    const context = { clearRect: vi.fn() };
    const gl = { CURRENT_PROGRAM: 1, getParameter: vi.fn(), getUniformLocation: vi.fn(), uniform1f: vi.fn() };
    const getContext = ((kind: string) => kind === 'webgl' ? gl : context) as unknown as HTMLCanvasElement['getContext'];
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(getContext);
    const callbacks: FrameRequestCallback[] = [];
    vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => { callbacks.push(callback); return callbacks.length; });
    vi.stubGlobal('ResizeObserver', class { observe(): void {} });
    vi.stubGlobal('fetch', async () => new Response(JSON.stringify(score)));
    const script = html.split('<script type="module">')[1].split('</script>')[0]
      .replace(/^import .*;\r?\n/gm, '');
    // Load the actual read-only palette module and already-initialized echo
    // exports introduced by the merged editor. Only browser rendering is mocked.
    const paletteSource = readFileSync(resolve(__dirname, '../../../../scripts/lateralus/rehearsal-palette.js'), 'utf8');
    const palette = new Function(paletteSource.replace(/^export /gm, '') +
      '\nreturn {smoothHuman,humanPaletteAt,paletteCycleAt};')();
    const run = new Function('JuliaRenderer', 'ContinuousSeedPath', 'smoothHuman',
      'humanPaletteAt', 'paletteCycleAt', 'initEchoWasm', 'rehearsal_echo_key_rgba',
      'rehearsal_echo_tap', `return (async()=>{${script}})();`);
    try {
      await run(Renderer, ContinuousSeedPath, palette.smoothHuman, palette.humanPaletteAt,
        palette.paletteCycleAt, async () => {}, generated.rehearsal_echo_key_rgba,
        generated.rehearsal_echo_tap);
      expect((window as Window & { rehearsalReady?: boolean }).rehearsalReady).toBe(true);
      const recorded = renders[renders.length - 1];
      const input = document.querySelector<HTMLInputElement>('#continuous-seed-file')!;
      const restore = document.querySelector<HTMLButtonElement>('#restore-recorded-seed')!;
      const status = document.querySelector<HTMLOutputElement>('#trajectory-status')!;
      const importFile = (name: string, json: string): void => {
        const file = new File([json], name, { type: 'application/json' });
        Object.defineProperty(file, 'text', { value: async () => json });
        Object.defineProperty(input, 'files', { configurable: true, value: [file] });
        input.dispatchEvent(new Event('change'));
      };
      importFile('trajectory-seed-demo.json', trajectory);
      await vi.waitFor(() => expect(status.value).toContain('trajectory/1'));
      const first = renders[renders.length - 1];
      expect(first.juliaSeed).not.toEqual(recorded.juliaSeed);
      expect(first.viewCenter).toEqual(recorded.viewCenter);

      const previousRecordedFrame = Math.floor(transport.time * score.fps);
      transport.time = 0.8616666666666667;
      expect(Math.floor(transport.time * score.fps)).toBe(previousRecordedFrame);
      transport.paused = false;
      audio.dispatchEvent(new Event('play'));
      callbacks.pop()!(0);
      const second = renders[renders.length - 1];
      expect(sample).toHaveBeenLastCalledWith(transport.time);
      expect(second.juliaSeed).not.toEqual(first.juliaSeed);
      expect(input.disabled).toBe(true);
      expect(restore.disabled).toBe(true);
      restore.click();
      expect(status.value).toContain('trajectory/1');
      audio.pause();

      importFile('invalid.json', '{"version":"invalid"}');
      await vi.waitFor(() => expect(status.value).toMatch(/^Path not loaded:/));
      audio.dispatchEvent(new Event('seeked'));
      expect(renders[renders.length - 1].juliaSeed).toEqual(second.juliaSeed);
      restore.click();
      expect(status.value).toBe('Recorded replay');
      expect(renders[renders.length - 1]).toEqual(recorded);
      expect(JSON.stringify(score.frames)).toBe(unchangedFrames);
      // The editor's same-origin preview still owns all non-audition state.
      const previewFrames = frames.map(frame => {
        const edited = Array.from(frame);
        edited[0] = -1.25;
        edited[2] = 0.4;
        edited[7] = 0.6;
        return edited;
      });
      const preview = { ...score, frames: previewFrames };
      window.dispatchEvent(new MessageEvent('message', {
        origin: location.origin, source: window.parent,
        data: { type: 'choreography-preview', score: preview },
      }));
      const edited = renders[renders.length - 1]!;
      expect(edited.juliaSeed.real).toBe(-1.25);
      expect(edited.viewCenter.real).toBe(0.4);
      expect(edited.colorBright).toBe(0.6);
      importFile('trajectory-seed-demo.json', trajectory);
      await vi.waitFor(() => expect(status.value).toContain('trajectory/1'));
      expect(renders[renders.length - 1]!.viewCenter).toEqual(edited.viewCenter);
      expect(renders[renders.length - 1]!.juliaSeed).not.toEqual(edited.juliaSeed);
      restore.click();
      expect(status.value).toBe('Editor preview');
      expect(renders[renders.length - 1]).toEqual(edited);
      expect(JSON.stringify(score.frames)).toBe(unchangedFrames);
    } finally {
      window.dispatchEvent(new Event('pagehide'));
      vi.restoreAllMocks();
      vi.unstubAllGlobals();
      document.body.innerHTML = '';
    }
  });
});
