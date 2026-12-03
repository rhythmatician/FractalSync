"""Exact max-min connectivity of a sampled 6-neighbor lattice (not continuum)."""
import numpy as np
from numba import njit

@njit(cache=True)
def root(parent,i):
    while parent[i]!=i:
        parent[i]=parent[parent[i]];i=parent[i]
    return i

@njit(cache=True)
def widest(field):
    n=field.shape[0];N=n*n*n;d=field.flatten();order=np.argsort(d)[::-1]
    parent=np.full(N,-1,np.int32);size=np.ones(N,np.int32);flags=np.zeros(N,np.int32)
    result=np.full(3,np.nan);left=3
    for i in order:
        x=i//(n*n);y=(i//n)%n;z=i%n
        parent[i]=i;flags[i]=(1 if x==0 else 0)|(2 if x==n-1 else 0)|(4 if y==0 else 0)|(8 if y==n-1 else 0)|(16 if z==0 else 0)|(32 if z==n-1 else 0)
        for j in range(6):
            if j==0:
                if x==0:continue
                k=i-n*n
            elif j==1:
                if x==n-1:continue
                k=i+n*n
            elif j==2:
                if y==0:continue
                k=i-n
            elif j==3:
                if y==n-1:continue
                k=i+n
            elif j==4:
                if z==0:continue
                k=i-1
            else:
                if z==n-1:continue
                k=i+1
            if parent[k]<0:continue
            a,b=root(parent,i),root(parent,k)
            if a==b:continue
            if size[a]<size[b]:a,b=b,a
            parent[b]=a;size[a]+=size[b];flags[a]|=flags[b]
        f=flags[root(parent,i)]
        for axis in range(3):
            if np.isnan(result[axis]) and (f&(3<<(2*axis)))==(3<<(2*axis)):
                result[axis]=d[i];left-=1
        if left==0:break
    return result

if __name__=='__main__':
    a=np.ones((8,8,8));a[4]=.25
    assert np.array_equal(widest(a),[.25,1,1])
