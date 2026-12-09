"""Spin-resolved virtual charge paths and a canonical four-charge trace."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def fock():
    catalog = [x for x in range(256) if x.bit_count()==4]
    idx = {x:i for i,x in enumerate(catalog)}
    n = len(catalog)
    edges = np.zeros((4,n,n))
    double = np.zeros(n,dtype=int)
    dip = np.zeros(n)
    coord = [-.5,.5,.5,-.5]
    for col,state in enumerate(catalog):
        for j in range(4):
            occ = (state>>(2*j))&3
            double[col] += occ==3
            dip[col] += coord[j]*(occ.bit_count()-1)
            for sigma in (0,1):
                before = 2*j+sigma
                after = 2*((j+1)%4)+sigma
                if not state&(1<<before) or state&(1<<after):
                    continue
                temp = state^(1<<before)
                swaps = (state&((1<<before)-1)).bit_count()+(temp&((1<<after)-1)).bit_count()
                edges[j,idx[temp|(1<<after)],col] = -(-1)**swaps
    return edges,double,dip


def effective(edges,dbl,dip):
    p = np.where(dbl==0)[0]
    rinv = np.diag([0 if x==0 else 1/x for x in dbl])
    hopping = edges.sum(axis=0)
    kinetic = hopping+hopping.T
    h2 = -(kinetic@rinv@kinetic)[np.ix_(p,p)]
    eigen,states = np.linalg.eigh(h2)
    ground = states[:,0]
    assert sum(eigen<eigen[0]+1e-9)==1 and abs(eigen[0]+12)<1e-10
    catalog = [x for x in range(256) if x.bit_count()==4]
    singlet = []
    for j in p:
        spins = tuple((catalog[j]>>(2*i+1))&1 for i in range(4))
        alternating = all(spins[i]!=spins[(i+1)%4] for i in range(4))
        singlet.append((2 if alternating else -1) if sum(spins)==2 else 0)
    singlet = np.array(singlet)
    assert singlet@singlet==12 and np.linalg.norm(h2@singlet+12*singlet)<1e-12
    paths = np.zeros((2,len(p),len(p)))
    counts = {}
    # Every loop winds once in the same sense and uses every edge once.
    for seq in itertools.permutations(range(4)):
        left = edges[seq[0]][p]@rinv@edges[seq[1]]
        right = edges[seq[2]]@rinv@edges[seq[3]][:,p]
        for d in (1,2):
            select = dbl==d
            path = -(left[:,select]@right[select])/d
            # At internal pi the two flux derivatives of the phase have positive sign.
            paths[d-1] += path+path.T
            weight = singlet@(path+path.T)@singlet
            if weight:
                key = f"middle_{d}_numerator_{weight:g}"
                counts[key] = counts.get(key,0)+1
    mag = paths.sum(axis=0)
    # Two-hop electric curvature: QDP is diagonal in real charge locations.
    mix = kinetic[:,p]
    alpha = 2*mix.T@np.diag(np.diag(rinv)**3*dip**2)@mix
    assert np.linalg.norm(mag@h2-h2@mag)<1e-9
    spin = []
    for level in (-12,-8,-4,0):
        sub = states[:,np.isclose(eigen,level)]
        spin.append(dict(energy2=level,degeneracy=sub.shape[1],
                         flux_eigen=np.linalg.eigvalsh(sub.T@mag@sub).tolist(),
                         mean_alpha=np.trace(sub.T@alpha@sub)/sub.shape[1]))
    partial = [ground@a@ground for a in paths]
    g_alpha = ground@alpha@ground
    assert abs(sum(partial)-72)<1e-10 and abs(g_alpha-12)<1e-10
    return dict(path_counts_with_singlet_norm12=counts,loop_by_middle_double=partial,ground_K=sum(partial),ground_alpha=g_alpha,
                warm_spin_K=np.trace(mag)/16,warm_spin_alpha=np.trace(alpha)/16,spin_levels=spin)


def hessian(e,v,first,second,temp):
    f = v.conj().T@first@v
    contact = np.diag(v.conj().T@second@v).real
    if temp==0:
        return contact[0]-2*sum(abs(f[1:,0])**2/(e[1:]-e[0]))
    w = np.exp(-(e-e[0])/temp)
    w /= w.sum()
    gap = e[:,None]-e[None,:]
    distinct = abs(gap)>1e-10
    divided = np.empty_like(gap)
    np.divide(w[:,None]-w[None,:],gap,out=divided,where=distinct)
    divided[~distinct] = (-np.broadcast_to(w[:,None],gap.shape)/temp)[~distinct]
    return w@contact+np.sum(divided*abs(f)**2)+(w@np.diag(f).real)**2/temp


def finite(edges,dbl,dip,u,temp):
    forward = edges.sum(axis=0)*np.exp(1j*np.pi/4)
    kinetic = forward+forward.conj().T
    h = u*np.diag(dbl)+kinetic
    e,v = np.linalg.eigh(h)
    flux = .25j*(forward-forward.conj().T)
    curvature = hessian(e,v,flux,-kinetic/16,temp)
    alpha = -hessian(e,v,-np.diag(dip),np.zeros_like(h),temp)
    return dict(U=u,T=temp,spin_gap=e[1]-e[0],flux_K=curvature,electric_alpha=alpha,
                scaled=[u**3*curvature,u**3*alpha],net=curvature-2.8*alpha)


def compute():
    data = fock()
    out = effective(*data)
    rows = [finite(*data,u,temp) for u,temp in ((8,0),(8,.15),(8,.4),(8,1),(32,0),(128,0),(256,0))]
    assert abs(rows[-1]["scaled"][0]-72)<.12
    assert abs(rows[-1]["scaled"][1]-12)<.02
    catalog = [x for x in range(256) if x.bit_count()==4]
    z0 = np.array([(x&0x55).bit_count()==2 for x in catalog])
    z0data = (data[0][:,z0,:][:,:,z0],data[1][z0],data[2][z0])
    first_roots = []
    for name,operators,lo,hi in [("all_spins",data,.15,.4),("fixed_two_up",z0data,.15,1.5)]:
        assert finite(*operators,8,lo)["net"]>0>finite(*operators,8,hi)["net"]
        for _ in range(26):
            mid = (lo+hi)/2
            if finite(*operators,8,mid)["net"]>0:
                lo = mid
            else:
                hi = mid
        first_roots.append(dict(sector=name,temperature_bracket=[lo,hi],
                                net_at_04=finite(*operators,8,.4)["net"]))
    return dict(singly_occupied_effective=out,finite=rows,bracketed_sign_changes=first_roots)


def close(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(close(x[k],y[k]) for k in x)
    if isinstance(x,list):
        return len(x)==len(y) and all(close(a,b) for a,b in zip(x,y))
    if isinstance(x,str):
        return x==y
    return math.isclose(x,y,abs_tol=2e-7,rel_tol=2e-7)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    out = compute()
    path = HERE/"independent_results.json"
    if p.parse_args().check:
        assert close(out,json.loads(path.read_bytes()))
        print("3506 independent OK: four directed hops, electric denominators and fixed-charge thermal traces")
    else:
        path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
