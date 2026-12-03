"""Figures and compact summary for the finite morphology-map research."""
from pathlib import Path
import json, warnings
import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, BoundaryNorm
from atlas import SLICES
HERE=Path(__file__).resolve().parent
E=HERE/'evidence';OUT=HERE/'plots';OUT.mkdir(exist_ok=True)

def load(name):return json.loads((E/f'{name}.json').read_text())
def arr(a,fn):return np.array([[fn(c) for c in r] for r in a['rows']],float)
def bott(c):return max(np.minimum(c['bottleneck_lo'],c['bottleneck_hi']))
def rich(c):
    v=[r['roughness'][0] for r in c['geometry']['poses'] if r['valid'] and r['hit']>=.8 and r['roughness'][0] is not None]
    return np.median(v) if v else np.nan

def delta_rough(c,d):
    vs=[abs(a['roughness'][0]-b['roughness'][0]) for a,b in zip(c['geometry']['poses'],d['geometry']['poses']) if a['valid'] and b['valid'] and a['hit']>=.8 and b['hit']>=.8 and a['roughness'][0] is not None and b['roughness'][0] is not None]
    return float(np.median(vs)) if vs else None

def heat(fig,ax,a,z,title,cm='viridis',vmin=None,vmax=None,contour=None):
    im=ax.pcolormesh(a['xs'],a['ys'],z,shading='nearest',cmap=cm,vmin=vmin,vmax=vmax);fig.colorbar(im,ax=ax,shrink=.8);ax.set_title(title,fontsize=10);ax.set(xlabel=a['xlabel'],ylabel=a['ylabel']);ax.tick_params(labelsize=8);ax.xaxis.label.set_size(8);ax.yaxis.label.set_size(8)
    if contour is not None:
        b=arr(a,bott)
        for t in contour:
            if b.min()<t<b.max():ax.contour(a['xs'],a['ys'],b,[t],colors='white',linewidths=.9,linestyles='dashed')
    if not a['name'].endswith('_fine') and 'negative' not in a['name']:ax.plot(a['xs'][3],a['ys'][3],'*',ms=10,c='#ffca65',markeredgecolor='#222',markeredgewidth=.5)

def panels(name):
    a=load(name);fig,axs=plt.subplots(2,3,figsize=(15,8),layout='constrained');z=arr(a,bott)
    heat(fig,axs[0,0],a,z,'Topology: robust sampled passage bottleneck','viridis',0,None,[.08]);heat(fig,axs[1,0],a,arr(a,lambda c:np.log10(1+c['topology_hi']['b1'])),'Topology: log10(1 + free-space handles)','magma')
    heat(fig,axs[0,1],a,arr(a,lambda c:c['dynamics']['prefix_entropy']),'Dynamics: 3-stage branch entropy (bits)','viridis');heat(fig,axs[1,1],a,arr(a,lambda c:c['dynamics']['log_expansion']),'Dynamics: mean log expansion / stage','cividis')
    heat(fig,axs[0,2],a,arr(a,lambda c:c['geometry']['high_coverage_fraction']),'Geometry: fraction of 16 poses with ≥80% hits','YlGn',0,1);heat(fig,axs[1,2],a,arr(a,rich),'Geometry: local log-depth variation','magma')
    fig.suptitle(f"{name.replace('_',' ')} | aligned finite morphology maps\nWhite dashed: bottleneck .08; gold: source preset; blank: missing valid high-coverage depth samples",fontsize=14);fig.savefig(OUT/(name+'.png'),dpi=150);plt.close(fig)

def summarize():
    summaries={};access=load('access_summary')
    for _,name,*_ in SLICES:
        a=load(name);r=[c for row in a['rows'] for c in row];b=arr(a,bott);g=arr(a,lambda c:c['geometry']['high_coverage_fraction']);rough=arr(a,rich);edges=a['edges'];vals=[]
        for edge in edges:
            j,i=edge['a'];jj,ii=edge['b'];dr=delta_rough(a['rows'][j][i],a['rows'][jj][ii]);vals.append(dr)
        def rho(x,y):
            if len(x)<3 or np.ptp(x)==0 or np.ptp(y)==0:return None
            return float(spearmanr(x,y).statistic)
        match=[(e['prefix_change'],d) for e,d in zip(edges,vals) if d is not None];corr=rho(*zip(*match)) if match else None
        summaries[name]=dict(samples=len(r),stable_span_count=sum(c['topology_lo']['span']==c['topology_hi']['span'] for c in r),threshold_stable_span_count=sum(len({t['span'] for t in c['thresholds']})==1 for c in r),bottleneck_range=[float(b.min()),float(b.max())],passing_bottleneck=int((b>.08).sum()),high_coverage_four_poses=int((g>=.25).sum()),median_depth_roughness_range=[float(np.nanmin(rough)),float(np.nanmax(rough))] if np.isfinite(rough).any() else None,free_fraction_range=[min(c['topology_hi']['free'] for c in r),max(c['topology_hi']['free'] for c in r)],max_prefix_change=max(e['prefix_change'] for e in edges),prefix_vs_free_change_spearman=rho([e['prefix_change'] for e in edges],[e['free_change'] for e in edges]),prefix_vs_matched_depth_roughness_change_spearman=corr,accessibility={k:v['largest'] for k,v in access[name].items()})
    returns={}
    for name in ('D_grid','D_julia','D_shape'):
        a=load(name+'_returns');r=[c for row in a['rows'] for c in row];returns[name]={}
        for p in ('period1','period2'):
            hs=[h for c in r for h in c[p]];returns[name][p]=dict(count_range=[min(len(c[p]) for c in r),max(len(c[p]) for c in r)],max_residual=max(h['residual'] for h in hs),min_branch_margin=min(h['margin'] for h in hs),multiplier_range=[min(h['multiplier'] for h in hs),max(h['multiplier'] for h in hs)],orientation_preserving=sum(h['orientation_preserving'] for h in hs))
    res=dict(coarse=summaries,returns=returns,base_return_counts={p:len(load('D_grid_returns')['rows'][3][3][p]) for p in ('period1','period2')},fine={},validation=load('validation'),effect_chart=load('effect_chart'))
    for name in ('C_scale','C_fold','D_grid','D_shape'):
        a=load(name+'_fine');b=arr(a,bott);res['fine'][name]=dict(samples=int(b.size),bottleneck_range=[float(b.min()),float(b.max())],passing_bottleneck=int((b>.08).sum()))
        if name=='C_fold':res['fine'][name]['angles_all_offsets_fail']=[x for i,x in enumerate(a['xs']) if b[:,i].max()<=.08]
    (E/'summary.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n');return res

def overview():
    fig,axs=plt.subplots(4,3,figsize=(13,15),layout='constrained')
    for row,name in enumerate(('A_positive','B_scale','C_scale','D_grid')):
        a=load(name);heat(fig,axs[row,0],a,arr(a,bott),name+' | passage bottleneck','viridis',0,None,[.08]);heat(fig,axs[row,1],a,arr(a,lambda c:c['dynamics']['prefix_entropy']),'Orbit prefix entropy (bits)','viridis');heat(fig,axs[row,2],a,arr(a,lambda c:c['geometry']['high_coverage_fraction']),'High-coverage pose fraction','YlGn',0,1)
    fig.suptitle('Four families, three aligned maps\nSame parameter coordinates within each row; color scales differ by metric and slice',fontsize=16);fig.savefig(OUT/'overview.png',dpi=150);plt.close(fig)

def accessibility_plot():
    ac=load('access_summary');fig,axs=plt.subplots(2,4,figsize=(16,8),layout='constrained')
    for ax,(_,name,*_) in zip(axs.flat,SLICES):
        a=load(name);d=load(name+'_access');best=ac[name]['0.08/0.80'];xs,ys=a['xs'],a['ys'];pose=best['pose'];n=len(xs);points=np.array([(x,y) for y in ys for x in xs]);ax.scatter(*points.T,s=13,c='#b8bdc3');chosen=set(best['vertices'])
        if pose is not None:
            for edge in d['edges']:
                i,j=edge['a'],edge['b']
                if i in chosen and j in chosen and max(edge['minimum_axis_bottleneck'])>.08 and edge['min_pose_hit'][pose]>=.8:ax.plot(points[[i,j],0],points[[i,j],1],c='#2d8c76',lw=1.3)
            if chosen:ax.scatter(*points[sorted(chosen)].T,c='#176c58',s=28)
        ax.set(title=f"{name} | {best['largest']}/49 (pose {pose})",xlabel=a['xlabel'],ylabel=a['ylabel']);ax.tick_params(labelsize=8);ax.xaxis.label.set_size(8);ax.yaxis.label.set_size(8)
    fig.suptitle('Largest sampled morphing component at one fixed camera\n80% foreground, bottleneck > .08, same spanning axis across each 5-state edge; not certified paths',fontsize=14);fig.savefig(OUT/'accessibility.png',dpi=150);plt.close(fig)

def fine_plot():
    fig,axs=plt.subplots(2,2,figsize=(12,9),layout='constrained')
    for ax,name in zip(axs.flat,('C_scale','C_fold','D_grid','D_shape')):
        a=load(name+'_fine');heat(fig,ax,a,arr(a,bott),name+' | robust sampled passage bottleneck','viridis',0,None,[.04,.08,.12])
    fig.suptitle('Refined passage maps | bottleneck normalized by local cube half-width\nDashed contours: .04, .08, .12 thresholds; computed on 24³ and 48³ grids',fontsize=14);fig.savefig(OUT/'refined_passages.png',dpi=160);plt.close(fig)

def periodic_plot():
    fig,axs=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    for i,name in enumerate(('D_grid','D_julia')):
        a=load(name);r=load(name+'_returns');heat(fig,axs[i,0],a,arr(r,lambda c:len(c['period1'])),'Regular repelling fixed points','viridis');heat(fig,axs[i,1],a,arr(r,lambda c:len(c['period2'])),'Detected primitive period-2 cycles','viridis');heat(fig,axs[i,2],a,arr(r,lambda c:np.median([h['log_scale'] for h in c['period2']])),'Median period-2 log expansion','cividis')
    fig.suptitle('D: branch-return dynamics | float64 candidate enumeration, not certified completeness',fontsize=14);fig.savefig(OUT/'D_periodic_returns.png',dpi=150);plt.close(fig)
if __name__=='__main__':
    for _,name,*_ in SLICES:panels(name)
    overview();accessibility_plot();fine_plot();periodic_plot();summarize()
