"""Two physical shears, common register transport, and the central-difference bracket."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def rotation_by_swaps(n,step):
    labels=list(range(n))
    count=0
    for i in range(n):
        wanted=(i-step)%n
        j=labels.index(wanted)
        while j>i:
            labels[j-1],labels[j]=labels[j],labels[j-1]
            j-=1
            count+=1
    return np.argsort(labels),count


def implementation(n,axis,sign):
    new=np.empty(n*n,dtype=int)
    count=0
    for fixed in range(n):
        rotated,c=rotation_by_swaps(n,sign*fixed)
        count+=c
        for moving,moved in enumerate(rotated):
            x,y=(moving,fixed) if axis==0 else (fixed,moving)
            u,v=(moved,fixed) if axis==0 else (fixed,moved)
            new[n*x+y]=n*u+v
    return new,count


def length_table(n,coords):
    diff=(coords[:,None,:]-coords[None,:,:]+n//2)%n - n//2
    candidates=[]
    for i in (-1,0,1):
        for j in (-1,0,1):
            x,y=np.moveaxis(diff+n*np.array([i,j]),-1,0)
            candidates.append(4*x*x+2*x*y+3*y*y)
    return np.min(candidates,axis=0)


def transport():
    n=13
    coords=np.array(list(np.ndindex((n,n))))
    labels=np.arange(n*n)
    count=0
    for axis,s in ((1,-1),(0,-1),(1,1),(0,1)):
        dest,swaps=implementation(n,axis,s)
        labels=dest[labels]
        count+=swaps
    F=np.array([[3,-1],[1,0]])
    expected=coords@F.T % n
    np.testing.assert_array_equal(coords[labels],expected)
    distances=length_table(n,coords)
    a=2*n+1
    bs=np.array([3*n+1,2*n+2])
    original=.2*distances[a,bs]
    time=math.pi/8
    rows=[]
    for order,perm in (("forward",labels),("reverse",np.argsort(labels))):
        inv=np.argsort(perm)
        moved=distances[np.ix_(inv,inv)]
        np.testing.assert_array_equal(moved[np.ix_(perm,perm)],distances)
        common=.2*moved[perm[a],perm[bs]]
        fixed=.2*distances[perm[a],perm[bs]]
        extra=fixed-original
        amp=np.mean(np.exp(-1j*time*extra))
        common_amp=np.mean(np.exp(-1j*time*(common-original)))
        rows.append(dict(order=order,arriving_A=coords[perm[a]].tolist(),
                         arriving_Bs=coords[perm[bs]].tolist(),
                         blank_energies=original.tolist(),common_energies=common.tolist(),
                         fixed_energies=fixed.tolist(),fixed_extra_work=extra.tolist(),
                         return_visibility_fixed=abs(amp),
                         return_visibility_common=abs(common_amp)))
    assert abs(rows[0]["return_visibility_fixed"])<3e-15
    return dict(N=n,sites=n*n,hold_time=time,axial_swap_count_per_complete_site_bank=count,
                cross_check_distance_entries=n**4,observations=rows)


def bracket():
    rows=[]
    alpha,beta=1,3
    for n in (24,48,96,192):
        h=2*math.pi/n
        points=np.arange(n)*h
        def derivative(f):
            return (np.roll(f,-1)-np.roll(f,1))/(2*h)
        v=np.exp(1j*alpha*points)
        w=np.exp(1j*beta*points)
        vw=v*derivative(w)-w*derivative(v)
        for ell in (2,n//3):
            f=np.exp(1j*ell*points)
            observed=v*derivative(w*derivative(f))-w*derivative(v*derivative(f))
            expected=vw*derivative(f)
            ratio=np.vdot(expected,observed)/np.vdot(expected,expected)
            analytic=math.cos(h*(ell+(alpha+beta)/2))/math.cos(h*(alpha+beta)/2)
            np.testing.assert_allclose(observed,analytic*expected,atol=8e-11)
            np.testing.assert_allclose(ratio,analytic,atol=2e-12)
            rows.append(dict(N=n,mode=ell,signed_ratio=ratio.real,
                             relative_norm_error=np.linalg.norm(observed-expected)/np.linalg.norm(expected)))
    return rows


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,str):
        return a==b
    return math.isclose(a,b,abs_tol=1e-12,rel_tol=1e-10)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    result=dict(transport=transport(),finite_difference=bracket())
    path=HERE/"independent_results.json"
    if ap.parse_args().check:
        assert same(result,json.loads(path.read_text(encoding="utf-8")))
        print("3660 independent OK")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
