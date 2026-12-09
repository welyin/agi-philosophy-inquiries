"""Alternating spin-1/2 chain: one-triplet data -> independent bound-triplet spectrum."""
import argparse
from functools import lru_cache
from itertools import combinations, product
import json
from math import cos, sin, pi, sqrt
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent


def translate(s, n):
    return ((s<<2)&((1<<n)-1)) | (s>>(n-2))


@lru_cache(maxsize=None)
def sector(dimers, magnet):
    n = dimers*2
    position = {}
    representatives = []
    lengths = []
    for spins in combinations(range(n),dimers+magnet):
        s=sum(1<<i for i in spins)
        if s in position:
            continue
        rep=s
        idx=len(representatives)
        representatives.append(s)
        count=0
        while s not in position:
            position[s]=(idx,count)
            s=translate(s,n)
            count+=1
        assert s==rep
        lengths.append(count)
    return representatives,np.array(lengths),position


def exchange_edges(dimers, magnet, J, Jp):
    reps,lengths,pos=sector(dimers,magnet)
    rows,cols,steps,weights=[],[],[],[]
    for j,rep in enumerate(reps):
        diag=0.0
        for a in range(2*dimers):
            b=(a+1)%(2*dimers)
            c=J if a%2==0 else Jp
            differ=((rep>>a)^(rep>>b))&1
            diag+=(-0.25 if differ else 0.25)*c
            if differ:
                i,s=pos[rep^(1<<a)^(1<<b)]
                rows.append(i); cols.append(j); steps.append(s)
                weights.append(c*sqrt(lengths[j]/lengths[i])/2)
        rows.append(j); cols.append(j); steps.append(0); weights.append(diag)
    return *(np.array(x) for x in (rows,cols,steps,weights)),lengths


def lowest(edges,dimers,mode,number):
    rows,cols,steps,weights,lengths=edges
    keep = (lengths*mode)%dimers==0
    indices=np.cumsum(keep)-1
    m=keep[rows]&keep[cols]
    row=indices[rows[m]]; col=indices[cols[m]]
    val=weights[m]*np.exp(2j*pi*mode*steps[m]/dimers)
    n=sum(keep)
    def multiply(v):
        term=val*v[col]
        return np.bincount(row,weights=term.real,minlength=n)+1j*np.bincount(row,weights=term.imag,minlength=n)
    if n<100:
        matrix=np.zeros((n,n),complex)
        np.add.at(matrix,(row,col),val)
        assert np.max(abs(matrix-matrix.conj().T))<1e-12
        return np.linalg.eigvalsh(matrix)[:number]
    rng=np.random.default_rng(3201)
    v=rng.standard_normal(n)+1j*rng.standard_normal(n)
    v/=np.linalg.norm(v)
    vectors=np.zeros((100,n),complex)
    diagonal=[]; off=[]
    for i in range(100):
        vectors[i]=v
        w=multiply(v)
        if i:
            w-=off[i-1]*vectors[i-1]
        diagonal.append(float(np.vdot(v,w).real))
        w-=diagonal[-1]*v
        w-=vectors[:i+1].T @ (vectors[:i+1].conj() @ w)
        off.append(float(np.linalg.norm(w)))
        if off[-1]<1e-12 or i==99:
            break
        v=w/off[-1]
    tri=np.diag(diagonal)+np.diag(off[:-1],1)+np.diag(off[:-1],-1)
    answer=np.linalg.eigvalsh(tri)[:number]
    # Low spectral edges must be converged independently of ten final Krylov vectors.
    assert np.max(abs(answer-np.linalg.eigvalsh(tri[:-10,:-10])[:number]))<2e-8
    return answer


def ring(dimers,J,Jp):
    z=lowest(exchange_edges(dimers,0,J,Jp),dimers,0,1)[0]
    edges=exchange_edges(dimers,1,J,Jp)
    lines=lowest(edges,dimers,dimers//2,2)-z
    one=[lowest(edges,dimers,k,1)[0]-z for k in range(dimers//2+1)]
    def first(i):
        i=i%dimers
        return one[min(i,dimers-i)]
    threshold=min(first(i)+first(dimers//2-i) for i in range(dimers))
    # Every state with S >= 2 also occurs at M=2 and has the same energy.
    m2=lowest(exchange_edges(dimers,2,J,Jp),dimers,dimers//2,1)[0]-z
    assert lines[1]+0.0001<m2
    return dict(dimers=dimers,bound_like_gap_meV=lines[1],
                isolated_one_triplet_dispersion_meV=one,
                separated_pair_threshold_from_finite_one_modes_meV=threshold,
                binding_meV=threshold-lines[1],lowest_M2_gap_meV=m2)


def transmission(k,Jp,p):
    width=p["packet_halfwidth_over_pi"]*pi
    distance=p["packet_transfer_dimers"]
    t=distance*p["hbar_meV_ps"]/(Jp*sin(k)/2)
    def calculate(n):
        dk=-width+2*width*(np.arange(n)+0.5)/n
        density=np.cos(pi*dk/(2*width))**2
        phase=Jp*(np.cos(k)-np.cos(k+dk))*t/(2*p["hbar_meV_ps"])
        return [float(abs(np.average(np.exp(1j*(distance*dk-b)),weights=density))**2)
                for b in (0,phase)]
    probabilities=calculate(1000)
    assert abs(probabilities[0])<1e-22 and max(abs(a-b) for a,b in zip(probabilities,calculate(1800)))<1e-10
    return dict(distance_in_dimers=distance, time_ps=t,initial_mode_overlap_probability=0.0,
                ideal_accepted_probability=probabilities[1],
                smallest_binding_across_packet_meV=Jp*(1-2*abs(cos((k-width)/2)))**2/4)


def compute():
    p=json.loads((ROOT/"inputs.json").read_text(encoding="utf-8"))
    J,Jp=p["J_meV"],p["Jprime_meV"]
    # Energy relative to singlet product; K is in dimer reciprocal units.
    delta=p["dimensionless_detuning_from_pi_over_pi"]*pi
    k=pi-delta
    ratio=abs(2*cos(k/2))
    w=1-ratio**2
    Eb=2*J-Jp*(1+4*cos(k/2)**2)/4
    sj,sp=p["J_width_meV"],p["Jprime_width_meV"]
    edges=list(product((J-sj,J+sj),(Jp-sp,Jp+sp)))
    pred=[2*j-jp/4 for j,jp in edges]
    ebind=[jp/4-13*jp*jp/(32*j) for j,jp in edges]
    narrow = dict(p, packet_halfwidth_over_pi=p["packet_halfwidth_over_pi"]/3,
                  packet_transfer_dimers=3*p["packet_transfer_dimers"])
    return dict(round=3201,
                edge_bound_first_meV=2*J-Jp/4,edge_binding_first_meV=Jp/4,
                edge_binding_second_meV=Jp/4-13*Jp**2/(32*J),
                local_calibration_energy_first_corners=[min(pred),max(pred)],
                second_binding_corners=[min(ebind),max(ebind)],
                local_pair_bound_sector_probability=sqrt(3)/pi-1/3,
                ideal_two_extended_ports=transmission(k,Jp,p),
                narrower_two_extended_ports=transmission(k,Jp,narrow),
                dimpy_subcritical_adjacent_Zeeman_meV=p["dimpy_b_axis_g"]*p["mu_B_meV_per_T"]*p["dimpy_field_T"],
                dimpy_first_closure_T=p["dimpy_gap_meV"]/(p["dimpy_b_axis_g"]*p["mu_B_meV_per_T"]),
                finite_momentum=dict(K_over_pi=k/pi,adjacency_probability=w,
                                     leading_pair_energy_meV=Eb,
                                     leading_binding_meV=Jp/4*(1-ratio)**2,
                                     group_velocity_in_dimers_per_ps=Jp*sin(k)/(2*p["hbar_meV_ps"])),
                exact_finite_rings=[ring(n,J,Jp) for n in p["ring_dimers"]])


def clean(x):
    if isinstance(x,dict): return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list): return [clean(v) for v in x]
    return float(f"{x:.8g}") if isinstance(x,(float,np.floating)) else x


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    out=clean(compute())
    path=ROOT/"results.json"
    if args.check:
        assert out==json.loads(path.read_text(encoding="utf-8"))
        print("3201 alternating-chain energies, bound weights and momentum sectors verified")
    else:
        path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
