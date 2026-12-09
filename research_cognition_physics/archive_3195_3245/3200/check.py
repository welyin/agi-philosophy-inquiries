"""Whole-system enclosure using the complete first neighborhood and its exact exterior Gram."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
import math
from pathlib import Path
import runpy
import numpy as np

HERE = Path(__file__).resolve().parent
PARAMS = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))


def local_data():
    old = runpy.run_path(str(HERE/PARAMS["source_geometry_program"]))
    geo = old["INPUT"]
    na, coords, edges, neighbors = old["graph"](geo["conventional_box"])
    initial = sum(int(bit)<<i for i,bit in enumerate(geo["expected_final_bits_in_edge_order"]))
    incident = [[] for _ in coords]
    for i,(a,b) in enumerate(edges):
        incident[a].append(i)
        incident[b].append(i)
    bondpairs = [(1<<a)|(1<<b) for group in incident for a,b in combinations(group,2)]
    masks = [sum(1<<e for e in v) for v in incident]
    def next_states(x):
        for mask in bondpairs:
            matched = mask & x
            if matched and matched!=mask:
                yield x^mask
    def charges(x):
        return [(1 if v<na else -1)*((x&m).bit_count()-2) for v,m in enumerate(masks)]
    def measure(x):
        q=charges(x)
        en=sum(s*s for s in q)//2
        retained=all(q[a]+q[b]==3 for a,b in geo["adjacent_positive_dimers"]) and all(q[a]==-2 for a in geo["negative_nodes"])
        pos2=[i for i,s in enumerate(q) if s==2]
        pos1=[i for i,s in enumerate(q) if s==1]
        same_content=(len(pos2)==len(pos1)==2 and q.count(-2)==3 and q.count(-1)==0)
        compact=same_content and any(a in neighbors[pos2[0]] and b in neighbors[pos2[1]]
                                     for a,b in [pos1, pos1[::-1]])
        return en,retained,same_content and not compact
    return initial, next_states, measure, charges, len(coords)


def packets(shell=False):
    initial, all_moves, measure, charges, nv = local_data()
    reference=measure(initial)[0]
    def moves(x):
        for y in all_moves(x):
            if not shell or measure(y)[0] == reference:
                yield y
    first_neighbors=sorted(moves(initial))
    witness=next(x for x in first_neighbors if measure(x)==(11,False,True))
    xor=initial^witness
    shifted_charge=[[i,a,b] for i,(a,b) in enumerate(zip(charges(initial),charges(witness))) if a!=b]
    states=[initial,*first_neighbors]
    if shell:
        next_layer={y for x in first_neighbors for y in moves(x)}-set(states)
        states.extend(sorted(next_layer))
    index={x:i for i,x in enumerate(states)}
    n=len(states)
    assert len(first_neighbors)==(8 if shell else 4*nv-22) and len(index)==n
    h=np.zeros((n,n))
    exterior=defaultdict(list)
    flags=[]
    counts=defaultdict(Counter)
    g=1 if shell else PARAMS["signed_exchange_over_Jzz"]
    for i,x in enumerate(states):
        energy,retained,split=measure(x)
        delta=energy-reference
        h[i,i]=delta
        flags.append([i!=0,not retained,split and delta==0])
        for y in moves(x):
            j=index.get(y)
            if j is None:
                exterior[y].append(i)
            else:
                h[i,j]=g
        if 1<=i<=len(first_neighbors):
            counts[delta]["all"]+=1
            counts[delta]["original_five_cuts_changed"]+=int(not retained)
            counts[delta]["same_multiplicities_unpaired"]+=int(split)
    assert np.array_equal(h,h.T)
    gram=np.zeros_like(h)
    for connected in exterior.values():
        for i in connected:
            for j in connected:
                gram[i,j]+=g*g
    assert not np.any(gram[0])
    second = h @ h[:,0]
    second_norm = math.sqrt(second @ second + h[:,0] @ gram @ h[:,0])
    denominator=1 if shell else 20
    assert np.isclose(abs(g)*denominator,1)
    integer_column=np.rint(denominator**2*second).astype(np.int64)
    boundary_integers=[round(denominator**2*g*sum(h[i,0] for i in connected)) for connected in exterior.values()]
    moment_numerator=int(integer_column @ integer_column)+sum(v*v for v in boundary_integers)
    assert moment_numerator==(168 if shell else 279228) and abs(second_norm**2 - moment_numerator/denominator**4)<1e-10
    first_cut_norm = math.sqrt(sum(h[i,0]**2 for i,row in enumerate(flags) if row[1]))
    guaranteed_time = (.2 / (first_cut_norm + math.sqrt(first_cut_norm**2 + .2*second_norm)))
    # Positive root of first_cut_norm*t + (second_norm/2)*t^2 = .1.
    assert abs(first_cut_norm*guaranteed_time + .5*second_norm*guaranteed_time**2 - .1) < 1e-10
    eigenvalues, v=np.linalg.eigh(h)
    weighted=v*v[0,:]
    cross=weighted.T @ gram @ weighted
    freq=eigenvalues[:,None]-eigenvalues[None,:]
    cases={}
    block_flags=np.array(flags).T
    for time in PARAMS["shell_limit_times_hbar_over_exchange" if shell else "times_hbar_over_Jzz"]:
        psi=weighted @ np.exp(-1j*eigenvalues*time)
        # Real part of the integrated boundary-current Gram phases (Gram is real symmetric).
        norm_integral=time*np.sum(cross*np.sinc(freq*time/np.pi))
        radius=math.sqrt(max(0,time*norm_integral)) + 1e-10
        trial=[np.sum(abs(psi[mask])**2) for mask in block_flags]
        def interval(p):
            return [round(max(0,math.sqrt(p)-radius)**2-1e-10,10) if math.sqrt(p)>radius else 0,
                    round(min(1,(math.sqrt(p)+radius)**2)+1e-10,10) if (math.sqrt(p)+radius)**2<1 else 1]
        cases[str(time)]={
            "whole_state_norm_error_upper":round(radius+1e-10,10),
            "basis_mismatch":interval(trial[0]),"original_five_cuts_failure":interval(trial[1]),
            "energy_11_and_same_content_unpaired":interval(trial[2]),
            "original_source_fidelity_QSL_lower":round(math.cos(min(math.pi/2,time*abs(g)*math.sqrt(len(first_neighbors))))**2-1e-10,10)}
    return {"exchange_in_used_units":g,"full_one_swap_neighbors":len(first_neighbors),
            "resonant_split_example_edge_ids":[i for i in range(xor.bit_length()) if xor>>i & 1],
            "resonant_split_example_charge_changes":[{'site':i,'before':a,'after':b} for i,a,b in shifted_charge],
            "integer_fourth_moment_numerator_over_scale_to_fourth":[moment_numerator,denominator],
            "dimension_of_computed_neighborhood":n,"number_of_reachable_states_just_outside":len(exterior),
            "norm_of_centered_hamiltonian_squared_on_initial":round(second_norm,10),
            "five_cut_survival_at_least_99_percent_for_all_times_below":round(guaranteed_time-1e-10,10),
            "one_step_states_by_diagonal_energy_change_Jzz":dict(sorted(counts.items())),
            "time_enclosures":cases}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    out={"round":3200,"full_time_unit_hbar_over_Jzz":packets(),"weak_exchange_limit_time_unit_hbar_over_exchange":packets(shell=True)}
    target=HERE/"results.json"
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8"))==json.loads(json.dumps(out))
        print("3200 OK: unrestricted XY neighborhoods and finite-time whole-system probability bounds")
    else:
        target.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
