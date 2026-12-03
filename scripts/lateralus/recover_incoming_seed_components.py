"""Recover outgoing generator sources through five original 0.7s blends.

Usage: python recover_incoming_seed_components.py SCORE REPLAY_DIR EVIDENCE_DIR
Existing artifacts supply all other terms; original timed outgoing input is
split using counterfactual replays and a coupled interaction correction.
"""
from pathlib import Path
import hashlib,json,sys
import numpy as np
score_path,root,evidence=map(Path,sys.argv[1:])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8'))
score=load(score_path);frames=np.asarray(score['frames'],float)
if score['fps']!=60:raise ValueError('Wrong frame clock')
plans=[('v1','verse1-prechorus','verse1-full','recorded_remainder',['radial','cyan']),('v2','verse2-detail','verse2-full','seed_base',['low']),('chorus2','chorus2','chorus2-full','timed_anchor',['bass']),('solo1','solo1','solo1-full','seed_base',['radial','cyan']),('solo2','solo2','solo2-full','recorded_remainder',['low','high'])]
for group,old_name,new_name,baseline_name,modes in plans:
 old_path=evidence/f'choreography-{old_name}-c-components.json';a=load(old_path)
 if a['reference_sha256']!=sha(score_path) or a['sample_rate_hz']!=60:raise ValueError(f'Wrong source {old_name}')
 components={s['id']:s for s in a['signals']};first=round(a['start_seconds']*60);count=len(components[baseline_name+'_re']['values']);length=min(42,count);paths={name:root/f'incoming-{group}-{name}.json' for name in ['base',*modes]};r={name:np.asarray(load(path)['frames'],float) for name,path in paths.items()};clean=r['base'][first:first+length,0]+1j*r['base'][first:first+length,1];old=np.asarray(components[baseline_name+'_re']['values'][:length])+1j*np.asarray(components[baseline_name+'_im']['values'][:length]);terms={name:r[name][first:first+length,0]+1j*r[name][first:first+length,1]-clean for name in modes};interaction=old-clean-sum(terms.values());
 for axis,part in [('re',clean.real),('im',clean.imag)]:
  component=components[baseline_name+'_'+axis];component['values'][:length]=part.tolist();component['label']='Timed baseline';component['source']='Original timed baseline with audited outgoing and incoming audio terms removed; blended using the original transition.'
 terms['interaction']=interaction
 for name,value in terms.items():
  for axis,part in [('re',value.real),('im',value.imag)]:
   components[f'outgoing_{name}_{axis}']={'id':f'outgoing_{name}_{axis}','label':f'Outgoing {name} response','source':'Outgoing section source counterfactual through the original transition; interaction retains source coupling.','units':'complex c','values':part.tolist()+[0.]*(count-length)}
 a['signals']=list(components.values());a['prior_evidence_sha256']=sha(old_path);a['incoming_replay_sha256']={name:sha(path) for name,path in paths.items()};all_terms=[name[:-3] for name in components if name.endswith('_re') and name[:-3]+'_im' in components];actual=np.zeros(count,complex)
 for name in all_terms:actual+=np.asarray(components[name+'_re']['values'])+1j*np.asarray(components[name+'_im']['values'])
 expected=frames[first:first+count,0]+1j*frames[first:first+count,1];error=float(np.max(abs(actual-expected)))
 if error>2e-12:raise ValueError(f'{group} score mismatch {error}')
 a['max_reference_error']=error;a['source_note']='Outgoing terms are generator counterfactuals with nonlinear interaction; scene transitions use original weights.';output=evidence/f'choreography-{new_name}-c-components.json';output.write_text(json.dumps(a,separators=(',',':'))+'\n',encoding='utf-8');print(group,count,'frames max error',error,'max interaction',float(np.max(abs(interaction))))
