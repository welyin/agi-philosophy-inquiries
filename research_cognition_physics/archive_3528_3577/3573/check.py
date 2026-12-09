"""All physical breakup partitions, with original fermion capacity and a transfer readout."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def partitions(nodes):
    if not nodes:
        yield []
        return
    first=nodes[0]
    for p in partitions(nodes[1:]):
        yield [(first,)]+p
        for j in range(len(p)):
            yield p[:j]+[(first,)+p[j]]+p[j+1:]


def count_channels(types):
    ed=-.34           # rigorous dimer lower bound from 3567, used only for the count comparison below
    ed_upper=-.114    # known variational result; ordering Ed<0 is used symbolically
    def floor(a,b,m):
        if a*b==0:
            return float(m if b else 0)
        if m==0:
            return 0.
        if (a,b)==(1,1):
            return ed if m==1 else (3-np.sqrt(5))/2
        if (a,b)==(1,2):
            return -1. if m==1 else 0.
        if (a,b)==(2,1):
            return -1. if m==1 else 1-np.sqrt(5)
        raise ValueError((a,b,m))

    counts={}
    surplus=set()
    for p in partitions(list(range(4))):
        if len(p)==1:
            continue
        fragment=[(sum(types[i]=="A" for i in block),sum(types[i]=="B" for i in block)) for block in p]
        limits=[range(min(a+2*b,2)+1) for a,b in fragment]
        for m in itertools.product(*limits):
            if sum(m)!=2:
                continue
            desc=tuple(sorted((a,b,k) for (a,b),k in zip(fragment,m)))
            tag=" + ".join(f"{a}A{b}B/{k}" for a,b,k in desc)
            counts[tag]=counts.get(tag,0)+1
            # Mark candidates by algebraic channel ordering, not by approximate energies.
            if any(a+b==3 for a,b in fragment):
                if sum(floor(a,b,k) for (a,b),k in zip(fragment,m))<0:
                    surplus.add(tag)
            else:
                dimers=sum(a==b==k==1 for a,b,k in desc)
                if dimers==2:
                    surplus.add(tag)
                elif dimers==1:
                    assert all((a,b,k)==(1,1,1) or floor(a,b,k)>=0 for a,b,k in desc)
                else:
                    assert all(floor(a,b,k)>=0 for a,b,k in desc)
    assert len(surplus)==3 and ed<=ed_upper<0
    return {"all_labelled_partitions_and_charges":sum(counts.values()),
            "distinct_chemical_partitions_and_charges":len(counts),
            "possible_lowest_types":sorted(surplus),"counts":dict(sorted(counts.items()))}


def positive_star(c):
    n=c["trial_half_width"]
    i,j=np.meshgrid(np.arange(-n,n+1),np.arange(-n,n+1),indexing="ij")
    d=i*i+j*j
    f=np.rint(10000*np.exp(-d/(32*c["trial_scalar_width"]**2)))
    g=np.rint(10000*np.exp(-d/(32*c["trial_vector_width"]**2)))
    strength=np.exp((1-d/16)/2)*(d<=576)
    p2=d*g*g
    v2=d/16*strength**2
    pv=d/4*g*strength
    F=(f*f).sum()
    P=p2.sum()
    z=13/80
    norm=F*F+2*z*z*F*P
    fv=np.sum(v2*f*f)
    y2=(2*F*fv+2*z*z*(F*np.sum(v2*p2)+P*fv-F*np.sum(pv*pv)-np.sum(f*pv)**2))/norm
    return y2


def compute(cfg):
    output=count_channels(cfg["nodes"])
    tcfg=json.loads((HERE/cfg["shared_star_input"]).read_bytes())
    bound=json.loads((HERE/cfg["certified_star_energy"]).read_bytes())["trimer_rational_energy_upper"]
    y2=positive_star(tcfg)
    assert y2 > -bound
    # Occupy both negative molecular orbitals in a clamped, perpendicular two-A source.
    s_to_p=np.eye(2)
    h=np.block([[np.zeros((2,2)),s_to_p],[s_to_p.T,np.eye(2)]])
    energies,orbitals=np.linalg.eigh(h)
    filled=orbitals[:,:2]
    y2_empty=np.linalg.norm(s_to_p.T@filled[:2,:])**2
    assert y2_empty>=-energies[:2].sum()
    output["mobile_one_A_two_B_trial"]={"energy_upper":bound,"short_time_charge_transfer":y2}
    output["clamped_two_A_one_B"]={"internal_energy":energies[:2].sum(),
                                  "short_time_charge_transfer":y2_empty}
    return output


def verify(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            verify(a[k],b[k])
    elif isinstance(a,list):
        assert a==b
    else:
        np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-12)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    data=compute(json.loads((HERE/"inputs.json").read_bytes()))
    dest=HERE/"results.json"
    if p.parse_args().check:
        verify(data,json.loads(dest.read_bytes()))
    else:
        dest.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
