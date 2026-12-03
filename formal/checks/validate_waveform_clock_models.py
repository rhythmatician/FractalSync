"""Additional held-out-seed and causal-prefix checks for the waveform comparator."""
import argparse
import json
from pathlib import Path

from compare_waveform_clock_models import fixture, replay


def run():
    t,y,*_=fixture('noisy_steady',seconds=8,seed=43)
    full=replay(t,y,False,True)
    prefix=replay(t[:280],y[:280],False,True)
    assert prefix==full[:len(prefix)]
    result={'prefix_records':len(prefix),'prefix_exact':True,'seed_controls':[]}
    # New noise realizations and disjoint 16 s records, not the original 24 s case.
    for seed in (7,103,721):
        for kind in ('noisy_steady','noisy_detune'):
            t,y,*_=fixture(kind,seconds=16,seed=seed)
            r=replay(t,y,False,True)
            selected=sum(z['accepted'] for z in r)
            result['seed_controls'].append({'seed':seed,'fixture':kind,'origins':len(r),'accepted':selected})
            print(result['seed_controls'][-1],flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(run(),indent=2,allow_nan=False)+'\n')
