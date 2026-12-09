"""Single-hole energy bounds from the carried physical directional records of a triangular slab."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
DIRS=((1,0),(0,1),(-1,1),(-1,0),(0,-1),(1,-1))
SIDE=6
SITES=tuple(itertools.product(range(SIDE),repeat=2))


def shift(x,d):
    return tuple((a+b)%SIDE for a,b in zip(x,d))


def active(x,hole):
    return frozenset(j for j,d in enumerate(DIRS) if shift(x,d)!=hole)


def level(m):
    # Read energies in units of the original t(5). Detuning/t=1, g/t=5.
    gap=math.sqrt(1+100*m)
    return (1-gap)/2,math.sqrt((1+1/gap)/2),math.sqrt((1-1/gap)/2)


def vector(arms):
    e,c,s=level(len(arms))
    v=np.zeros(7)
    v[0]=c
    for j in arms:
        v[1+j]=-s/math.sqrt(len(arms))
    return v


def movement(path,inspect=False):
    start=(0,0)
    hole=start
    source={x:x for x in SITES if x!=start}
    for step in path:
        new=shift(hole,step)
        source[hole]=source.pop(new)
        hole=new
    overlap=1.
    extra=0.
    counts={}
    for end,old in source.items():
        before,after=active(old,start),active(end,hole)
        if before==after:
            continue
        v=vector(before)
        u=vector(after)
        overlap*=float(v@u)
        key=f"{len(before)}to{len(after)}_common{len(before&after)}"
        counts[key]=counts.get(key,0)+1
        # Actual post-hop energy measured in the new seven-role block.
        h=np.diag([0.]+[1.]*6)
        for j in after:
            h[0,1+j]=h[1+j,0]=5
        ev,vec=np.linalg.eigh(h)
        assert np.linalg.norm(h@u-ev[0]*u)<2e-13
        extra+=float(v@h@v)-ev[0]
    if inspect:
        return dict(reference_overlap=overlap,no_excitation_probability=overlap**2,
                    energy_above_post_hop_ground_in_t=extra,changed_site_counts=counts)
    return overlap


def calculate():
    e5,c5,s5=level(5)
    e6,c6,s6=level(6)
    z55=c5*c5+4*s5*s5/5
    z56=c5*c6+s5*s6*math.sqrt(5/6)
    z=z55**3*z56**6
    step=movement([DIRS[0]],True)
    assert abs(z-step["reference_overlap"])<2e-13
    rows=[]
    for ki,kj in ((0,0),(math.pi,0),(2*math.pi/3,-2*math.pi/3)):
        gamma=sum(math.cos(ki*i+kj*j) for i,j in DIRS)
        second=0.
        for a,b in itertools.product(DIRS,repeat=2):
            word=movement([a,b])
            second+=word*math.cos(ki*(a[0]+b[0])+kj*(a[1]+b[1]))
        upper=-z*gamma
        variance=second-upper**2
        assert -1e-11<variance<36*(1-z*z)+1e-11
        gap=1-e5
        b=gap-6
        lower=(upper+b-math.sqrt((b-upper)**2+4*variance))/2
        residue=1/(1+variance/(b-upper)**2)
        rows.append(dict(k=[ki,kj],gamma=gamma,first_kinetic_moment_in_t=upper,
                         kinetic_second_moment_in_t2=second,full_energy_variance_in_t2=variance,
                         ground_weight_lower=residue,formation_lower_in_t=6*(e5-e6)+lower,
                         formation_upper_in_t=6*(e5-e6)+upper))
    bound=rows[-1]["formation_lower_in_t"]-rows[0]["formation_upper_in_t"]
    assert bound>1.84
    return dict(t=math.exp(-12),g_over_t=5.,detuning_over_t=1.,periodic_side=SIDE,
                hole_adjacency_loss_in_t=6*(e5-e6),unrestricted_formation_lower_in_t=6*(e5-e6)-6,
                local_multiarm_gap_in_t=1-e5,one_step=step,momentum_bounds=rows,
                corner_minus_centre_lower_in_t=bound)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=3e-9,abs_tol=2e-10),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    path=HERE/"independent_results.json"
    result=calculate()
    if parser.parse_args().check:
        compare(result,json.loads(path.read_text(encoding="utf8")))
        print("3577 real moving vacancy, routed records, two kinetic moments and band separation verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
