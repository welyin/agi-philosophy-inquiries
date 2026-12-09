"""Exhaust Gauss sectors, evaluate JW boundary signs, and follow both ring arms."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def gauss_sector(baseline, length, ring):
    # flux bits equal E+1/2; the open chain has both exterior bits fixed to 1.
    states = {}
    for links in itertools.product((0, 1), repeat=length if ring else length-1):
        fields = (links[-1], *links) if ring else (1, *links, 1)
        matter = tuple(int(j+1 in baseline) + fields[j+1]-fields[j] for j in range(length))
        if all(x in (0, 1) for x in matter):
            states[links] = matter
    return states


def fermion_sign(matter, sender, receiver):
    lo,hi = sorted((sender,receiver))
    return (-1)**sum(matter[lo+1:hi])


def audit_sector(baseline, sites, ring, phases):
    states = gauss_sector(baseline, sites, ring)
    signs = {}
    degree_total = 0
    for fields,matter in states.items():
        assert sum(matter) == len(baseline)
        for edge,field in enumerate(fields):
            if field != 1:
                continue
            new_fields = list(fields)
            new_fields[edge] = 0
            new_matter = states.get(tuple(new_fields))
            if new_matter is None:
                continue
            receiver = (edge+1)%sites
            predicted = list(matter)
            assert predicted[edge] == 1 and predicted[receiver] == 0
            predicted[edge],predicted[receiver] = 0,1
            assert tuple(predicted) == new_matter
            sign = fermion_sign(matter,edge,receiver)
            expected = (-1)**(len(baseline)-1) if edge == sites-1 else 1
            assert sign == expected
            # Both terms carry the same link operator and the same c-number link phase.
            hopping = np.exp(1j*phases[edge])
            assert abs(sign*hopping - expected*hopping) < 1e-15
            signs.setdefault("seam" if edge == sites-1 else "interior",set()).add(sign)
            degree_total += 1
    return {"states":len(states), "undirected_hops":degree_total,
            "underlying_matter_number":len(baseline),
            "CAR_over_hardcore_signs":{k:sorted(v) for k,v in signs.items()}}


def do_arm(baseline, edges, phases, source, fermion=False, conditional_phase=False):
    sites=len(phases)
    n=np.array([int(x+1 in baseline) for x in range(sites)])
    b=n.copy()
    ref=np.zeros(sites,dtype=int)
    ref[0]=1
    ref_background=ref.copy()
    E=np.ones(sites,dtype=int)
    amplitude=1+0j
    for link in edges:
        i=link-1
        j=(i+1)%sites
        walker = n if source == "matter" else ref
        assert E[i] == 1 and walker[i] == 1 and walker[j] == 0
        sign = fermion_sign(n,i,j) if fermion and source == "matter" else 1
        if conditional_phase and source == "matter" and link == 1 and n[9] and not n[8]:
            sign *= -1
        amplitude *= -1j * np.exp(1j*phases[i]) * sign
        walker[i],walker[j]=0,1
        E[i]=0
        assert np.array_equal(E-np.roll(E,1),n-b+ref-ref_background)
    assert np.array_equal(n,b) and np.array_equal(ref,ref_background) and not any(E)
    return amplitude


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    spec=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    L=spec["sites"]
    phases=spec["common_link_phases_rad"]
    neutral=spec["neutral_baseline_sites"]
    result={"open_neutral":audit_sector(neutral,L,False,phases)}
    for name in ("neutral","compensated"):
        b=spec[f"{name}_baseline_sites"]
        runs=spec["one_based_positive_hop_edges"]
        result[f"{name}_ring"]=audit_sector(b,L,True,phases)
        ref=do_arm(b,runs["reference"],phases,"reference")
        Z={}
        for label,fermion,conditional in (("hardcore",False,False),("CAR",True,False),
                                        ("hardcore_extra_local_phase",False,True)):
            matter=do_arm(b,runs[str(len(b))],phases,"matter",fermion,conditional)
            overlap=ref.conjugate()*matter
            assert abs(overlap.imag)<1e-13 and abs(abs(overlap)-1)<1e-13
            Z[label]=max(0.0,min(1.0,round((1+overlap.real)/2,10)))
        result[f"{name}_end_bright_prob"]=Z
    assert result["open_neutral"]["states"]==89
    assert result["neutral_ring"]["states"]==123
    assert result["neutral_end_bright_prob"]==dict(hardcore=1,CAR=1,hardcore_extra_local_phase=1)
    assert result["compensated_end_bright_prob"]==dict(hardcore=1,CAR=0,hardcore_extra_local_phase=0)
    min_delta=spec["endpoint_visibility_lower"]*math.cos(spec["total_residual_phase_bound_rad"])/2
    margin=min_delta-spec["full_record_probability_error"]
    result["conditional_bright_lower_and_dark_upper"]=[round(.5+margin,9),round(.5-margin,9)]
    result["new_design_pulse_seconds"]=1/(4*spec["new_resonant_coupling_over_h_Hz"])
    result["ten_pulse_seconds"]=L*result["new_design_pulse_seconds"]
    path=HERE/"results.json"
    if args.check:
        assert result==json.loads(path.read_text(encoding="utf8"))
        print("3865 main results verified")
    else:
        path.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
