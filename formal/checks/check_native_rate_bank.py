"""Offline causal reference for #109, not a runtime replacement.
Run: python check_native_rate_bank.py > native-rate-bank-results.json
Requires NumPy and SciPy. Output phase refers to n-delay, not availability n.
"""
import json
import numpy as np
from scipy.signal import firwin, kaiserord, lfilter, upfirdn


class Band:
    """Real PCM -> complex demodulation -> causal FIR -> integer decimation."""
    def __init__(self, fs, fc, width, min_output_rate=0):
        self.fs, self.fc, self.width = fs, fc, width
        stop = 1.5 * width
        self.decimation = max(1, int(fs // max(8 * width, min_output_rate)))
        if not (fc-width > 0 and fc+width < fs/2 and
                stop < fs/(2*self.decimation) and
                stop < min(2*fc, fs-2*fc)-width):
            raise ValueError('invalid support or image separation')
        taps, beta = kaiserord(80, (stop-width)/(fs/2))
        taps |= 1
        self.h = firwin(taps, (width+stop)/2, window=('kaiser', beta), fs=fs)
        self.delay = (taps-1)//2
        self.reset()

    def reset(self):
        self.n = 0
        self.state = np.zeros(len(self.h)-1, dtype=complex)

    def process(self, x):
        n = self.n + np.arange(len(x), dtype=np.int64)
        if not len(n):
            return n, np.empty(0, dtype=complex)
        mixed = 2*x*np.exp(-2j*np.pi*self.fc*n/self.fs)
        z, self.state = lfilter(self.h, [1.], mixed, zi=self.state)
        self.n += len(x)
        keep = (n % self.decimation == 0) & (n >= 2*self.delay)
        return n[keep], z[keep]


def run():
    rows = []
    for fs in (44100, 48000, 96000):
        for fc, width in ((1000, 100), (20000, 1000)):
            b = Band(fs, fc, width)
            n = np.arange(fs//2)
            f = fc + .8*width
            x = .7*np.cos(2*np.pi*f*n/fs + .37)
            k, z = b.process(x)
            truth = .7*np.exp(1j*(2*np.pi*(f-fc)*(k-b.delay)/fs+.37))
            gain = np.mean(z*np.conj(truth))/np.mean(abs(truth)**2)
            err = np.max(abs(z-truth))/.7
            # Independent batch polyphase implementation, same coefficients.
            ref = upfirdn(b.h, 2*x*np.exp(-2j*np.pi*fc*n/fs), down=b.decimation)
            parity = np.max(abs(z-ref[k//b.decimation]))
            # Arbitrary input chunk boundaries must not change output identity.
            b.reset()
            out = [b.process(x[i:i+997]) for i in range(0,len(x),997)]
            assert np.array_equal(k,np.concatenate([v[0] for v in out]))
            chunk = np.max(abs(z-np.concatenate([v[1] for v in out])))
            b.reset()
            ka, za = b.process(x[:len(x)//2])
            assert np.array_equal(ka,k[:len(ka)])
            prefix = np.max(abs(za-z[:len(za)]))
            # Tone in the stopband that would alias into baseband if decimated raw.
            alias_f = fc + fs/b.decimation
            if alias_f >= fs/2:
                alias_f = fc - fs/b.decimation
            assert 0 < alias_f < fs/2
            b.reset()
            _, rejected = b.process(np.cos(2*np.pi*alias_f*n/fs+.2))
            alias_db = 20*np.log10(max(np.sqrt(np.mean(abs(rejected)**2)),1e-15))
            rows.append(dict(fs=fs,center=fc,half_width=width,output_rate=fs/b.decimation,
                taps=len(b.h),delay_ms=1000*b.delay/fs,gain=float(abs(gain)),
                phase_error_rad=float(np.angle(gain)),max_relative_complex_error=float(err),
                alias_probe_hz=alias_f,alias_db=float(alias_db),
                polyphase_error=float(parity),chunk_error=float(chunk),prefix_error=float(prefix)))
            assert err < .002 and alias_db < -65 and max(parity,chunk,prefix) < 1e-10
    # Same two partials: a wide channel preserves their 40 Hz interaction;
    # a narrow one centered on 1 kHz rejects the other. No note labels used.
    fs=48000; n=np.arange(2*fs); x=.5*np.cos(2*np.pi*1000*n/fs)+.5*np.cos(2*np.pi*1040*n/fs)
    beats=[]
    for width in (100, 10):
        b=Band(fs,1000,width,min_output_rate=400); k,z=b.process(x); t=(k-b.delay)/fs
        e=abs(z)**2
        # Fit DC and the complex 40 Hz coefficient at the effective timestamps.
        design=np.column_stack((np.ones(len(t)),np.cos(2*np.pi*40*t),np.sin(2*np.pi*40*t)))
        dc,c,s=np.linalg.lstsq(design,e,rcond=None)[0]
        beats.append(dict(half_width=width,output_rate=fs/b.decimation,dc=float(dc),
                          beat_amplitude=float(np.hypot(c,s)),modulation_depth=float(np.hypot(c,s)/dc)))
        if width == 100:
            # Reapply the same primitive to the real squared envelope.
            mod = Band(fs/b.decimation,40,10)
            km, zm = mod.process(e)
            expected = .5*np.exp(2j*np.pi*40*t[0])
            recursive_err = float(np.max(abs(zm-expected))/.5)
            assert recursive_err < .002
            recursive = dict(center=40, amplitude=float(abs(np.mean(zm))),
                             expected_amplitude=.5, max_relative_complex_error=recursive_err,
                             total_delay_ms=1000*(b.delay/fs+mod.delay/mod.fs))
    assert beats[0]['modulation_depth']>.99 and beats[1]['modulation_depth']<.002
    return dict(scope='offline native-rate FIR candidate; no Rust, perceptual, or performance acceptance',
                numpy=np.__version__,rows=rows,beating=beats,recursive=recursive)


if __name__=='__main__':
    print(json.dumps(run(),indent=2,sort_keys=True))
