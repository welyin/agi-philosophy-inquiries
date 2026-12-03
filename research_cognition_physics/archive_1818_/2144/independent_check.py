"""A neutral ordered pair can circle a ring without access to the single-charge flux."""
import argparse
import hashlib
import json
from math import pi
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def make_ring(ap, am, t=.16):
    size=len(ap)
    states=[(x,r) for x in range(size) for r in range(1,size)]
    ix={s:i for i,s in enumerate(states)}
    h=np.diag([r for x,r in states]).astype(complex)
    arc={}
    for x,r in states:
        bits=np.zeros(size,dtype=int)
        bits[(x+np.arange(r))%size]=1
        arc[x,r]=bits
    for x,r in states:
        if r==size-1:
            continue
        i=ix[x,r]
        for new, angle in (((x,r+1),ap[(x+r)%size]), (((x-1)%size,r+1),-am[(x-1)%size])):
            j=ix[new]
            assert sum(abs(arc[new]-arc[x,r]))==1
            h[j,i]=-t*np.exp(1j*angle)
            h[i,j]=h[j,i].conjugate()
    phases=np.array([np.exp(1j*(arc[x,r]@ap)) for x,r in states])
    return h, phases, ix


def circuit(directions, ap, am):
    size=len(ap)
    x=0
    phase=0.
    for direction in directions:
        if direction==1:
            # The positive charge goes first, preserving the actual allowed oriented arc.
            phase+=ap[(x+1)%size]+am[x]
        else:
            # The negative charge goes first; both actual charges move left.
            phase-=am[(x-1)%size]+ap[x]
        x=(x+direction)%size
    assert x==0
    return phase


def evaluate():
    ap=np.array([.3,-.2,.4,-.1,.15,pi/2-.55])
    size=len(ap)
    h0,_,ix=make_ring(np.zeros(size),np.zeros(size))
    rows=[]
    for case,am in [('opposite',-ap),('common',ap)]:
        h,d,_=make_ring(ap,am)
        values,modes=np.linalg.eigh(h)
        fixed=abs(values-1.)<1e-11
        weight=np.sum(abs(modes[ix[0,1],fixed])**2)
        wound=circuit([1]*size,ap,am)
        reference=circuit([1,-1]*(size//2),ap,am)
        relative=np.exp(1j*(wound-reference))
        if case=='opposite':
            assert np.max(abs(h-d[:,None]*h0*d.conj()[None,:]))<1e-14
            assert abs(weight-1/size)<1e-12
        else:
            assert not np.any(fixed)
        rows.append(dict(case=case, E_equals_f_spectral_weight_from_local_parent=round(float(weight),11),
                         closest_energy_distance_over_f=round(float(np.min(abs(values-1.))),11),
                         conditional_interferometer_plus_probability=round(float((1+relative.real)/2),11)))
    return dict(site_count=size, same_isolated_magnitude_of_either_hop_over_f=.16,
                positive_charge_wilson_angle_over_pi=.5, result=rows,
                real_single_hops_on_either_arm=2*size, maximum_occupied_arc_length_on_either_arm=2)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    raw=json.dumps(evaluate(),indent=2)+'\n'
    path=HERE/'independent_results.json'
    if parser.parse_args().check:
        assert path.read_text(encoding='utf8')==raw
    else:
        path.write_text(raw,encoding='utf8')
    print(hashlib.sha256(raw.encode()).hexdigest()[:12])
