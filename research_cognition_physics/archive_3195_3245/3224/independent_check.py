"""Exact joint-reflection selection rule and rigorous four-hop positive window."""
import argparse
from collections import defaultdict
import cmath
from fractions import Fraction
import json
import math
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
B = runpy.run_path(str(HERE.parent / "3221" / "check.py"))
CONFIG, IDX, ARM = B["CONFIGS"], B["INDEX"], B["ARM"]
BIAS = math.pi / 4
KAPPA, WIDTH = .25, .125
START, END = IDX[(0,0,0,0)], IDX[(1,0,0,1)]
LINKS = [(j,0,1,2,3) for j in range(3)] + [(3,0,1,3,4),(3,1,2,5,6)]


def network(neutral_sign):
    edges = [dict() for _ in CONFIG]
    reflect = []
    parity = []
    for i, cfg in enumerate(CONFIG):
        twin = tuple(5-x if j<3 and x>=2 else
                     {3:4,4:3,5:6,6:5}.get(x,x) if j==3 else x
                     for j,x in enumerate(cfg))
        reflect.append(IDX[twin])
        parity.append(-1 if neutral_sign==-1 and cfg[3] in (1,5,6) else 1)
        for axis, left, right, plus, minus in LINKS:
            choice=cfg[axis]
            if choice not in (left,right):
                continue
            for bridge,sigma in ((plus,1),(minus,-1)):
                dest=list(cfg)
                dest[axis]=bridge
                j=IDX[tuple(dest)]
                transfer=(1 if axis<3 else neutral_sign)*sigma if choice==right else 0
                amp=-cmath.exp(1j*sigma*BIAS) if choice==right else 1.
                edges[i][j]=(transfer,amp)
                edges[j][i]=(-transfer,complex(amp).conjugate())
    return edges, reflect, parity


def check_symmetry(edges, twin, parity, diag):
    assert np.array_equal(diag,np.array(diag)[twin])
    for i, neighbors in enumerate(edges):
        for j, (shift, z) in neighbors.items():
            alt_shift, w = edges[twin[i]][twin[j]]
            assert alt_shift == -shift
            # The phase is an eighth root of unity. Reflection adds -pi*alt_shift/2.
            angle = round(cmath.phase(z) / BIAS)
            alt_angle = round(cmath.phase(w) / BIAS)
            parity_angle = 4 if parity[i] != parity[j] else 0
            assert (angle - alt_angle + 2*alt_shift - parity_angle) % 8 == 0


def restricted_walks(edges):
    paths=[]
    def grow(path,phase):
        if len(path)==5:
            if path[-1]==(END,0):
                paths.append((path,phase))
            return
        i,m=path[-1]
        for j,(d,z) in edges[i].items():
            grow(path+[(j,m+d)],phase*z)
    grow([(START,0)],1.)
    return paths


def path_integral(path, phase, diag, duration):
    # Exact simplex Taylor coefficients for the diagonal propagation along a fixed four-hop path.
    values=[(diag[i]-diag[START]+KAPPA*m*m)*duration for i,m in path]
    order=78
    homogeneous=[1.]+[0.]*order
    for x in values:
        for n in range(1,order+1):
            homogeneous[n]+=x*homogeneous[n-1]
    integral=sum((-1j)**n*h/math.factorial(4+n) for n,h in enumerate(homogeneous))
    v=max(abs(x) for x in values)
    tail=math.exp(v)*v**(order+1)/math.factorial(order+1)
    common=(ARM*duration)**4
    return phase*common*integral, common*tail/24


def path_counts(edges):
    # All matter walks to the target, including every mechanical sideband, upper-bound same-band walks.
    counts={START:1}
    answer=[]
    for _ in range(18):
        following=defaultdict(int)
        for i,num in counts.items():
            for j in edges[i]:
                following[j]+=num
        counts=following
        answer.append(counts.get(END,0))
    return answer


def central_counts(edges, steps=10):
    levels={(START,0):1}
    ret=[]
    for _ in range(steps):
        following=defaultdict(int)
        for (i,m),value in levels.items():
            for j,(dm,_) in edges[i].items():
                following[j,m+dm]+=value
        levels=following
        ret.append(levels.get((END,0),0))
    return ret


def finite_window(edges,paths,diag,duration):
    parts=[path_integral(path,z,diag,duration) for path,z in paths]
    amp=sum(x[0] for x in parts)
    error=sum(x[1] for x in parts)
    # The selected shortest paths use only m=0,+1,-1. Initial compact momentum support |u|<=WIDTH.
    error+=len(parts)*(ARM*duration)**4/math.factorial(4)*KAPPA*(2*WIDTH+WIDTH**2)*duration
    walks=path_counts(edges)
    central=central_counts(edges)
    assert walks[0:4]==[0,0,0,24] and walks[4]==0
    assert central[3]==len(parts)
    error+=sum((central[n-1] if n<=len(central) else walks[n-1])
               *(ARM*duration)**n/math.factorial(n) for n in range(6,19))
    v=max(len(x) for x in edges)*ARM*duration
    error+=math.exp(v)*v**19/math.factorial(19)
    # Roundoff allowance, larger than the sum of simplex Taylor absolute arithmetic errors here.
    error+=1e-8
    assert abs(amp)>error
    return {"duration_hbar_over_Jzz":duration,"paths_with_zero_net_recoil":len(parts),
            "sixth_order_matter_walk_count":walks[5],"sixth_order_return_band_walk_count":central[5],
            "complex_four_hop_modulus":abs(amp),
            "total_amplitude_tolerance":error,
            "same_packet_joint_probability_bounds":
                [(abs(amp)-error)**2,(abs(amp)+error)**2]}


def run():
    diag=B["diagonals"]("intact_two_dimers")
    out={}
    for name,sign in (("same",1),("opposite",-1)):
        edge,twin,par=network(sign)
        check_symmetry(edge,twin,par,diag)
        paths=restricted_walks(edge)
        assert len(paths)==12 and par[START]==1 and par[END]==sign
        phase_sum=sum(z for _,z in paths)
        assert abs(phase_sum - (12 if sign==1 else 0))<1e-12
        out[name]={"initial_and_final_internal_parities":[par[START],par[END]],
                   "fourth_moment_central_sideband_over_v4":round(abs(phase_sum),9)}
        if sign==1:
            assert all(abs(z-1)<1e-12 for _,z in paths)
            assert max(abs(m) for path,_ in paths for _,m in path)<=1
            assert max(abs(diag[i]-diag[START]) for path,_ in paths for i,_ in path)<161.65
            assert 2.12<ARM<2.13 and max(map(len,edge))==10
            t = Fraction(1,250)
            # Lower bound on the real part of each ordered simplex integrand.
            fourth = (1-(162*t)**2/2)*12*(Fraction(212,100)*t)**4/24
            x = 10*Fraction(213,100)*t
            # exp(x) <= 1/(1-x); odd-length walks cannot reach this endpoint.
            tail = x**6/(720*(1-x))
            assert fourth-tail > Fraction(13,10**10)
            out[name]["strict_probability_lower_bound_at_time_0p004"] = 1.69e-18
            out[name]["finite_windows"]=[finite_window(edge,paths,diag,t) for t in (.05,.06,.08)]
        else:
            out[name]["same_reflection_even_packet_probability_any_time"]=0
    return out


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(j) for j in x]
    return float(f"{x:.10g}") if isinstance(x,float) else x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=rounded(run())
    path=HERE/"independent_results.json"
    if args.check:
        assert out==json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print("3224 full reflection and matched-packet bound verified")

