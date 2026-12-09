"""Finite binding of two neutral partners to two charged cores on the same ring."""

import argparse
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np


OUT=Path(__file__).with_name("independent_results.json")
L=8
ONE=[(1<<a)|(1<<b) for a,b in combinations(range(L),2)]
CONFIG=[(b,f) for b in ONE for f in ONE]
INDEX={c:i for i,c in enumerate(CONFIG)}
DOUBLE=np.array([(b&f).bit_count() for b,f in CONFIG])


def rotate(c):
    return tuple(((n<<1)&255)|(n>>7) for n in c)


def orbits():
    unseen=set(CONFIG)
    out=[]
    while unseen:
        c=min(unseen)
        orb=[]
        while c not in orb:
            orb.append(c)
            unseen.remove(c)
            c=rotate(c)
        out.append(orb)
    return out


def blocks(phi_core, phi_neutral, t_core=1.,t_neutral=1.):
    """Both sorted occupancy species use hard-core coordinates; fermionic edge sign
    equals a pi twist for exactly two particles of that species."""
    orb_all=orbits()
    out=[]
    for m in range(L):
        chosen=[orb for orb in orb_all if m*len(orb)%L==0]
        lookup={c:(j,l,len(orb)) for j,orb in enumerate(chosen) for l,c in enumerate(orb)}
        mat=np.zeros((len(chosen),len(chosen)),complex)
        for i,orb in enumerate(chosen):
            c=orb[0]
            for species,flux,rate in [(0,phi_core,t_core),(1,phi_neutral,t_neutral)]:
                for pos in range(L):
                    for direction in (-1,1):
                        nxt=(pos+direction)%L
                        if not(c[species]>>pos&1) or c[species]>>nxt&1:
                            continue
                        new=list(c)
                        new[species]^=(1<<pos)|(1<<nxt)
                        target=lookup.get(tuple(new))
                        if target is not None:
                            j,l,n=target
                            phase=direction*flux/L+2*math.pi*m*l/L
                            mat[j,i]-=rate*math.sqrt(len(orb)/n)*np.exp(1j*phase)
        assert np.allclose(mat.conj().T,mat)
        pair_count=np.array([(o[0][0]&o[0][1]).bit_count() for o in chosen])
        out.append((mat,pair_count))
    assert sum(len(h) for h,_ in out)==len(CONFIG)
    return out


def ground(bset, cost):
    candidates=[]
    for kinetic, count in bset:
        h=kinetic-cost*np.diag(count)
        eig,vec=np.linalg.eigh(h)
        gs=vec[:,abs(eig-eig[0])<1e-9]
        assert np.linalg.norm(h@gs-eig[0]*gs)<1e-10
        candidates.append((float(eig[0]),gs.shape[1],float(np.sum(abs(gs[count==2,:])**2))))
    g=min(row[0] for row in candidates)
    vals=[(n,p) for en,n,p in candidates if abs(en-g)<1e-9]
    return [g,sum(p for _,p in vals)/sum(n for n,_ in vals)]


def direct_ground(phi_pi,neutral_fermion,cost):
    """Independent arithmetic with explicit fermion anticommutation at seam."""
    h=np.diag((-cost*DOUBLE).astype(float))
    for col,config in enumerate(CONFIG):
        for s in (0,1):
            conf=config[s]
            for x in range(L):
                y=(x+1)%L
                if not(conf>>x&1) or conf>>y&1:
                    continue
                target=list(config)
                target[s]^=(1<<x)|(1<<y)
                row=INDEX[tuple(target)]
                sign=1
                if s==0 and phi_pi and y==0:
                    sign=-1
                if s==1 and neutral_fermion:
                    mid=conf & sum(1<<z for z in range(min(x,y)+1,max(x,y)))
                    sign=(-1)**mid.bit_count()
                h[row,col]=h[col,row]=-sign
    return float(np.linalg.eigvalsh(h)[0])


def evaluate():
    cache={(p,f):blocks(math.pi*p,math.pi*f) for p in (0,1) for f in (0,1)}
    rows=[]
    matched=32/math.sqrt(17.)
    for u in [0.,2.,4.,matched,8.,16.]:
        e0,p0=ground(cache[0,1],u)
        epi,ppi=ground(cache[1,1],u)
        bos0,_=ground(cache[0,0],u)
        bospi,_=ground(cache[1,0],u)
        if u==8.:
            for p,ref in [(0,e0),(1,epi)]:
                assert abs(direct_ground(p,True,u)-ref)<2e-11
            assert abs(direct_ground(1,False,u)-bospi)<2e-11
        rows.append({"U_over_t":u,"E0_BF":e0,"Epi_BF":epi,"difference_BF":epi-e0,
                     "difference_BB":bospi-bos0,"P_two_bound_at_0_pi": [p0,ppi]})
    entries=[ground(blocks(-2*(2*math.pi*k/12),math.pi),matched) for k in range(4)]
    lo,hi=2.,4.
    for _ in range(17):
        mid=(lo+hi)/2
        e0=ground(cache[0,1],mid)[0]
        epi=ground(cache[1,1],mid)[0]
        if epi>e0:
            lo=mid
        else:
            hi=mid
    # Actual one-bond, one-core/one-partner transfer with no pair hop in H.
    # States LL, LR, RL, RR (core position first). A neutral partner elsewhere
    # does not cross this non-seam link in the fixed addressed preparation.
    hop=np.array([[0.,-1.],[-1.,0.]])
    h=np.kron(hop,np.eye(2))+np.kron(np.eye(2),hop)-np.diag([matched,0.,0.,matched])
    w,v=np.linalg.eigh(h)
    tau=math.pi*math.sqrt(17.)/2
    psi=v@(np.exp(-1j*w*tau)*v[0,:])
    assert np.isclose(abs(psi[-1])**2,1.)
    half_rabi=math.pi/math.sqrt(matched**2+16.)
    at_half=v@(np.exp(-1j*w*half_rabi)*v[0,:])
    separated=float(sum(abs(at_half[[1,2]])**2))
    assert np.isclose(separated,17/162)
    mismatch=[]
    for neutral_rate in [.95,1.05]:
        changed=h+(neutral_rate-1)*np.kron(np.eye(2),hop)
        en,ev=np.linalg.eigh(changed)
        after=ev@(np.exp(-1j*en*tau)*ev[0,:])
        mismatch.append(float(abs(after[-1])**2))
    assert rows[0]["difference_BF"]>0 and rows[-1]["difference_BF"]<0
    return {"num_sites":L,"direct_dimension":len(CONFIG),"two_core_two_partners":rows,
            "one_bond":{"U_over_t":matched,"transfer_time_hbar_over_t":tau,
                        "end_right_pair_probability":float(abs(psi[-1])**2),
                        "maximum_intermediate_separation":separated,
                        "same_time_at_neutral_rate_.95_and_1.05":mismatch},
            "one_numerical_sign_crossing_bracket_U_over_t":[lo,hi],
            "same_calibration_Z12_k0_to_k3_E_and_both_bound":entries}


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(v) for v in x]
    if isinstance(x,float):
        return float(f"{x:.9g}")
    return x


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    res=rounded(evaluate())
    if ap.parse_args().check:
        assert res==json.loads(OUT.read_text(encoding="utf-8"))
        print("3206 independent BF core and partner check passed")
    else:
        OUT.write_text(json.dumps(res,indent=2)+"\n",encoding="utf-8")
