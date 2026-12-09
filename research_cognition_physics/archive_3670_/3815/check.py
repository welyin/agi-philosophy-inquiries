"""Compile a four-register population comparator from nearest-neighbor gates."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
N=16
rows=np.arange(N)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def bit(state,j):
    return (state >> (3-j)) & 1


def index(bits):
    return sum(v << (3-j) for j,v in enumerate(bits))


def circuit():
    gates=[]

    def adjacent(c,t):
        assert abs(c-t)==1
        gates.extend([("H",t),("CZ",c,t),("H",t)])

    def remote(c,t):
        move=1 if t>c else -1
        path=list(range(c,t+move,move))
        links=list(zip(path,path[1:]))
        if len(links)==1:
            adjacent(*links[0])
            return
        for edge in (links+links[-2::-1]+links[1:]+links[-2:0:-1]):
            adjacent(*edge)

    def map_pair():
        remote(3,1)
        remote(3,2)

    map_pair()
    gates.append(("H",3))
    signs=(-1,-1,1,-1)
    for hi in range(4):
        size=1<<hi
        gray=[j^(j>>1) for j in range(size)]
        for i,word in enumerate(gray):
            sign=signs[hi]
            for j in range(hi):
                if word & (1<<j):
                    sign*=signs[hi-1-j]
            gates.append(("Zphase",hi,sign*math.pi/16))
            flip=word^gray[(i+1)%size]
            if flip:
                remote(hi-flip.bit_length(),hi)
    gates.append(("H",3))
    map_pair()
    return gates


def operator(gate):
    tag,j=gate[:2]
    b=bit(rows,j)
    if tag=="CZ":
        return np.diag(1-2*b*bit(rows,gate[2]))
    if tag=="Zphase":
        return np.diag(np.exp(1j*gate[2]*(1-2*b)))
    out=np.zeros((N,N))
    out[rows,rows]=(1-2*b)/math.sqrt(2)
    out[rows^(1<<(3-j)),rows]=1/math.sqrt(2)
    return out


def calculate():
    cfg=read(HERE/"inputs.json")
    prev=read(HERE/cfg["source"])
    hold=prev["hold_s"]
    prep=read(HERE/cfg["source_results"])["one_way_probability_with_registered_errors"]
    thermal=(HERE/cfg["thermal"]).resolve()
    settings=read(thermal)
    gap_hz=read(thermal.parent/settings["gap"])["marker_gap_Hz"]
    h=read(thermal.parent/settings["base"])["Planck_Js"]
    energy=sum(v*bit(rows,i) for i,v in enumerate(cfg["energy_weights"]))
    ladder=cfg["battery_levels"]
    middle=cfg["initial_battery_level"]
    full=np.eye(N,dtype=complex)
    lifted=np.zeros((N,len(ladder),N),dtype=complex)
    lifted[:,middle,:]=full
    gates=circuit()
    counts=Counter(g[0] for g in gates)
    usage=Counter(tuple(sorted(g[1:])) for g in gates if g[0]=="CZ")
    work_stops=[0]+[g[1] for g in gates if g[0]=="H" and g[1]<3]+[0]
    trips=sum(abs(i-j) for i,j in zip(work_stops,work_stops[1:]))
    for gate in gates:
        mat=operator(gate)
        full=mat@full
        updated=np.zeros_like(lifted)
        for x,y in zip(*np.nonzero(mat)):
            shift=energy[y]-energy[x]
            src=slice(max(0,-shift),min(len(ladder),len(ladder)-shift))
            dst=slice(max(0,shift),min(len(ladder),len(ladder)+shift))
            updated[x,dst,:]+=mat[x,y]*lifted[y,src,:]
        lifted=updated
        np.testing.assert_allclose((abs(lifted)**2).sum(axis=(0,1)),1,atol=2e-13)
    target=np.eye(N,dtype=complex)
    first,second=map(index,cfg["active_pair"])
    target[[first,second],:]=target[[second,first],:]
    full*=np.exp(1j*math.pi/16)
    lifted*=np.exp(1j*math.pi/16)
    np.testing.assert_allclose(full,target,atol=2e-13)
    np.testing.assert_allclose(lifted[:,middle,:],target,atol=2e-13)
    np.testing.assert_allclose(np.delete(lifted,middle,axis=1),0,atol=2e-13)
    f1=bit(rows,3).astype(bool)
    prob=[]
    for b,l in ((0,0),(0,1),(1,0),(1,1)):
        prob.append(float(np.sum(abs(full[f1,index((b,l,0,0))])**2)))
    xreads=[]
    # Two counterpropagating inputs in a degenerate energy sector carry +/- phase to F.
    for sign in (1,-1):
        wave=(np.eye(N)[index((1,0,1,0))]+sign*np.eye(N)[first])/math.sqrt(2)
        out=full@wave
        xreads.append(float(np.vdot(out,out[rows^1]).real))
    np.testing.assert_allclose(xreads,[1,-1],atol=2e-13)
    err=counts["CZ"]*cfg["design_error_per_CZ"]+(len(gates)-counts["CZ"])*cfg["design_error_per_local"]+cfg["design_error_extra_preparation_readout"]
    assert counts=={"H":102,"CZ":50,"Zphase":15}
    return {"gate_counts":dict(sorted(counts.items())),"nearest_pair_CZ_counts":[usage[i,i+1] for i in range(3)],
            "comparison_matrix_and_battery_return_verified_on_columns":N,
            "gapped_local_H_and_one_battery_nearest_moves_home":[len(work_stops)-2,trips],
            "endpoint_all_bare_energy_sectors_verified":True,
            "conditional_flags_B_L_00_01_10_11":[round(v,10) for v in prob],
            "retained_X_of_flag_for_phase_plus_minus":[round(v,10) for v in xreads],
            "addition_to_earlier_material":{"working_dual_rails":4,"single_electron_orbitals":8,
                 "working_electrons_per_comparator":4,"two_groups_if_keep_all_outputs_electrons":8,
                 "old_split_electrons_retained":2,"ladder_capacity_units_of_gap":max(ladder),
                 "midladder_initial_energy_J":float(f"{middle*h*gap_hz:.12g}")},
            "conditional_design_total_probability_halfwidth":round(err,8),
            "signed_flag_mixed_difference_floor":round(1-4*err,8),
            "conditional_X_abs_min":round(1-2*err,8),
            "old_split_only_probability_before_extra_loading":prep,
            "serial_two_body_time_at_design_rate_ns":round(1e9*counts["CZ"]/(2*cfg["conditional_rate_example_Hz"]),8),
            "equal_edge_frequency_Hz_for_original_hold_time_local_time_zero":round(counts["CZ"]/(2*hold),2)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    path=HERE/"results.json"
    if args.check:
        assert result==read(path)
    else:
        with path.open("x",encoding="utf8",newline="\n") as f:
            f.write(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(result,ensure_ascii=False))
