"""Recover recorded offline spiral boundary jets and matched export nodes."""

import hashlib
import json
from pathlib import Path
from runpy import run_path
import sys

import numpy as np
from scipy.interpolate import BPoly, CubicSpline


def sha(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def main() -> None:
    track_path, snapshot_path, original_path, approved_path, output_path, fullhd_path, renderer_path = map(Path, sys.argv[1:8])
    manifest_bytes = (snapshot_path/'spiral-endpoints.json').read_bytes()
    manifest_constants_bytes = Path(sys.argv[8]).read_bytes() if len(sys.argv)>8 else manifest_bytes
    export_bytes = (snapshot_path/'rehearsal.json').read_bytes()
    page_bytes = (snapshot_path/'rehearsal.html').read_bytes()
    shader_bytes = (snapshot_path/'julia-rehearsal.frag').read_bytes()
    clip_bytes = (snapshot_path/'approved-deep-zoom.mp4').read_bytes()
    approved_bytes = approved_path.read_bytes()
    original_bytes = original_path.read_bytes()
    renderer_bytes = renderer_path.read_bytes()
    if b"render-inner-eye-smooth-ride.py" not in renderer_bytes or b"['make_track']()" not in renderer_bytes:
        raise ValueError('full-HD renderer is not bound to the expected trajectory source')
    with fullhd_path.open('rb') as stream:
        fullhd_digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    manifest, exported, approved = map(json.loads, (manifest_bytes, export_bytes, approved_bytes))
    constants = json.loads(manifest_constants_bytes).get('offline_constants')
    if not constants:
        raise ValueError('verified offline renderer constants manifest required')
    track = run_path(str(track_path))
    t, seed, _, _, center, zoom, angle = track['make_track']()
    if len(t) != 1129 or manifest['last_clip_frame'] != len(t)-1:
        raise ValueError('wrong offline clip source')
    raw = np.c_[seed.real,seed.imag,center.real,center.imag,np.log(zoom),angle,
                .52+.018*(t-t[0]),np.ones(len(t)),np.full(len(t),.5),np.ones(len(t))]
    expected = np.asarray([manifest['entry'],manifest['exit']], dtype=float)
    samples = [raw[:7].copy(), raw[-7:].copy()]
    for n in range(2):
        # Match historically authored equivalent phase/angle representatives.
        for field, period in [(5, 2*np.pi), (6, 1.)]:
            edge = 0 if n == 0 else -1
            samples[n][:,field] += period*round((expected[n,0,field]-samples[n][edge,field])/period)
    jets=[]
    for n, s in enumerate(samples):
        idx = 0 if n == 0 else 6
        coefficients=np.polynomial.polynomial.polyfit(np.arange(7)-idx,s,4)
        jet=np.stack((s[idx],coefficients[1]*30,2*coefficients[2]*30**2))
        jet[1:,6:]=0
        jet[1,6]=.018
        jets.append(jet)
    maximum = float(np.max(abs(np.asarray(jets)-expected)))
    if maximum > 5e-9:
        raise ValueError(f'offline source and captured manifest differ: {maximum}')
    fields = manifest['fields']
    # The export score is the actual surrounding matched choreography, not
    # the later live rehearsal score. Preserve each identity separately.
    frames = np.asarray(exported['frames'], dtype=float)
    fps = exported['fps']
    if fps != 60 or frames.shape[1] < 11:
        raise ValueError('matched export score lacks expected style field')
    palette_interval=frames[round(479.25*fps):round(523.*fps)+1,8]
    if not np.all(palette_interval == constants['css_palette']):
        raise ValueError('matched export CSS palette does not match the offline clip')
    columns = [0,1,2,3,4,9,5,6,7,10]
    nodes = []
    for name, sec, frame_index, fit, raw_samples, jet in [
        ('entry', manifest['first_song_frame_30fps']/30,0,'forward',samples[0],jets[0]),
        ('exit', manifest['last_song_frame_30fps']/30,len(t)-1,'backward',samples[1],jets[1])]:
        idx=round(sec*fps)
        row=frames[idx,columns].copy()
        row[4]=np.log(row[4])
        # Rotation/phase differences by a whole period are equivalent;
        # retain unwrapped recorded representatives in the displayed node.
        delta=row-jet[0]
        for col,period in [(5,2*np.pi),(6,1.)]:
            delta[col]-=period*round(delta[col]/period)
        error=float(np.max(abs(delta)))
        if error > 5e-9:
            raise ValueError(f'{name}: matched export value mismatch {error}')
        nodes.append({'boundary':name,'song_seconds':sec,'clip_frame':frame_index,
                      'score_frame':idx,'values':jet[0].tolist(),
                      'first_derivative_per_second':jet[1].tolist(),
                      'second_derivative_per_second_squared':jet[2].tolist(),
                      'fit_direction':fit,'source_samples':raw_samples.tolist(),
                      'matched_export_value_error':error})
    original = np.asarray(json.loads(original_bytes)['frames'], dtype=float)
    if original.shape[0] != len(frames) or original.shape[1] != 10:
        raise ValueError('wrong original live score')
    live=np.c_[original[:,[0,1,2,3,4,9,5,6,7]],np.zeros(len(original))]
    live[:,4]=np.log(live[:,4])
    def live_jet(index):
        indices=np.arange(index-5,index+6)
        coefficients=np.polynomial.polynomial.polyfit(indices-index,live[indices],3)
        return np.stack((live[index],coefficients[1]*fps,2*coefficients[2]*fps**2))
    pre, post = 479.25, 523.
    left,right=live_jet(round(pre*fps)),live_jet(round(post*fps))
    entry,exit_=jets
    # Reproduce the original guide-spline knots and Hermite constraints.
    path_specs=[
      ('pre',[pre,480.65,481.45,482.40,nodes[0]['song_seconds']],
       [left[0],[.345,.41,-.02,.20,np.log(6.2),left[0,5]+.18,left[0,6]+.025,.81,.77,.20],
        [.04,.60,-.28,.67,np.log(6.),left[0,5]+.34,left[0,6]+.045,.87,.68,.47],
        [-.62,.43,-.69,.50,np.log(13.),entry[0,5]-.16,entry[0,6]-.070,.97,.53,.88],entry[0]],left,entry),
      ('post',[nodes[1]['song_seconds'],nodes[1]['song_seconds']+.32,521.68,post],
       [exit_[0],[-.737,.127,.21,.29,np.log(10.),exit_[0,5],exit_[0,6]+.018,.97,.51,.88],
        [-.743,.123,.23,.28,np.log(9.),exit_[0,5]-.015,exit_[0,6]+.023,.91,.53,.65],right[0]],exit_,right),
    ]
    paths=[]
    for name,times,values,left_jet,right_jet in path_specs:
        guide=CubicSpline(times,values)
        knots=[np.stack([guide(x),guide(x,1),guide(x,2)]) for x in times]
        knots[0],knots[-1]=left_jet,right_jet
        path=BPoly.from_derivatives(times,knots)
        indices=np.arange(round(times[0]*fps),round(times[-1]*fps)+1)
        values=np.asarray(path(indices/fps))
        values[:,4]=np.exp(values[:,4]);values[:,9]=np.clip(values[:,9],0,1)
        actual=frames[indices][:,columns]
        error=float(np.max(abs(values-actual)))
        if error>5e-9:
            raise ValueError(f'{name}: matched export curve mismatch {error}')
        paths.append({'side':name,'times':times,'knot_jets':[v.tolist() for v in knots],
                      'interpolation':'piecewise quintic Hermite in declared field spaces',
                      'first_frame':int(indices[0]),'sampled_frames':len(indices),
                      'matched_export_samples':actual.tolist(),'max_export_frame_error':error,
                      'offline_style':'clip to [0,1] after interpolation'})
    out={'version':1,'kind':'frozen_offline_clip_boundary_constraints',
         'reference_sha256':sha(approved_bytes),'matched_export_score_sha256':sha(export_bytes),
         'matched_export_page_sha256':sha(page_bytes),'matched_export_shader_sha256':sha(shader_bytes),
         'offline_clip_sha256':sha(clip_bytes),'manifest_sha256':sha(manifest_bytes),
         'full_hd_clip_sha256':fullhd_digest,'full_hd_render_source_sha256':sha(renderer_bytes),
         'track_source_sha256':sha(track_path.read_bytes()),'pre_join_score_sha256':sha(original_bytes),
         'fps':fps,'offline_fps':30,'clip_frames':len(t),'fields':fields,'nodes':nodes,'adjacent_paths':paths,
         'offline_renderer_constants': constants,
         'renderer_constants_manifest_sha256': sha(manifest_constants_bytes),
         'discrete_palette': {'value': constants['css_palette'],
                              'first_frame': round(479.25*fps),
                              'end_frame_exclusive': round(523.*fps)+1,
                              'derivatives': 'not applicable to categorical mode'},
         'fit':{'sample_count':7,'degree':4,'method':'one-sided polynomial least squares on source frame offsets',
                'coordinates':'log_zoom; unwrapped angle and palette phase',
                'palette':'exact linear rate 0.018 cycles/s; saturation, brightness and style held constant'},
         'limitations':'Recorded fitted endpoint derivatives are estimates, not exact continuous derivatives of a decoded MP4. The full-HD render script references the same trajectory source, but pixel-for-pixel video parity is not established. The matched export score and shader are a distinct historical render from the later live rehearsal. Presentation style and palette equivalence must be retained; browser float precision differs from the offline float64 renderer. These nodes describe handoffs, not editable clip internals.'}
    output_path.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'clip_frames':len(t),'source_jet_error':maximum,'node_values_error':[n['matched_export_value_error'] for n in nodes]}))


if __name__ == '__main__':
    main()
