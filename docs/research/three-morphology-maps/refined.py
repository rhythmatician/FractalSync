"""Denser samples of C/D slices. Reuses the tested map harness."""
import numpy as np
import maps
from pathlib import Path
maps.SLICES=[(id,name+'_fine',title,xk,xn,np.linspace(xs[0],xs[-1],43 if name=='C_fold' else 21).tolist(),yk,yn,(ys if name=='C_fold' else np.linspace(ys[0],ys[-1],21).tolist())) for id,name,title,xk,xn,xs,yk,yn,ys in maps.SLICES if name in ('C_scale','C_fold','D_grid','D_shape')]
if __name__=='__main__': maps.run(Path(__file__).resolve().parent/'evidence',24,48,None)
