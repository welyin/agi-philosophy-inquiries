"""Two marked open chains exchange real unmarked cycles, including the competing history."""
import argparse
import cmath
import importlib.util
import itertools
import json
import math
from collections import Counter
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode=True


def initial_state(na, nb):
    # The two fixed labels are 0 and 1. Entries give the successor of each label.
    p = [0]*(na+nb+2)
    for cycle in ([0,*range(2,na+2)], [1,*range(na+2,na+nb+2)]):
        for i,j in zip(cycle,cycle[1:]+cycle[:1]):
            p[i]=j
    return tuple(p)


def move(p, pair):
    i,j = pair
    successor = list(p)
    successor[i],successor[j] = successor[j],successor[i]
    return tuple(successor)


def sector(p):
    seen = set()
    def cycle(first):
        entries = []
        x = first
        while x not in seen:
            entries.append(x)
            seen.add(x)
            x=p[x]
        return entries
    a = cycle(0)
    if 1 in a:
        return ("joined",a.index(1)-1)
    b = cycle(1)
    loose = sorted(len(cycle(i)) for i in range(2,len(p)) if i not in seen)
    return ("split",len(a)-1,len(b)-1,tuple(loose))


def join_choices(na, nb, x):
    return sum(1 for i in range(1,na+1) for j in range(1,nb+1) if i+nb-j==x)


def audit_paths(na, nb, k):
    p = initial_state(na,nb)
    pairs = list(itertools.combinations(range(2,len(p)),2))
    first_counts = Counter()
    complete = Counter()
    final = ("split",na-k,nb+k,())
    for pair in pairs:
        mid = move(p,pair)
        label = sector(mid)
        first_counts[label]+=1
        for next_pair in pairs:
            if sector(move(mid,next_pair))==final:
                complete[label]+=1
    one_ring = ("split",na-k,nb,(k,))
    reverse_choices = k*nb
    assert first_counts[one_ring]==na-k
    one = complete[one_ring]
    assert one==k*(na-k)*nb
    joined = {}
    for x in range(na+nb+1):
        count = join_choices(na,nb,x)*join_choices(na-k,nb+k,x)
        assert complete[("joined",x)]==count
        if count:
            joined[str(x)]=count
    two = sum(joined.values())
    assert one+two==sum(complete.values())
    normalization=len(pairs)**2
    return {
        "emitted_length":k, "final":[na-k,nb+k],
        "source_vertex_over_g":(na-k)*math.sqrt(k),
        "source_vertex_over_input_energy_for_epsilon_one":(na-k)*math.sqrt(k)/na,
        "receiver_vertex_over_g":nb*math.sqrt(k),
        "choices_to_absorb_into_receiver_per_intermediate_representative":reverse_choices,
        "single_ring_path_weight":one,"both_markers_joined_by_arc_length":joined,
        "all_joined_path_weight":two,
        "coherent_success_probability":((one+two)/normalization)**2,
        "with_only_ring_vs_joined_record_probability":(one**2+two**2)/normalization**2,
        "marked_ring_pi_phase_signed_amplitude":(two-one)/normalization,
        "isolated_ring_success_probability":(one/normalization)**2,
    }


def resolved_lines(matrix, inverse, d, source, receiver):
    """Full Hermitian two-open-state plus one-ring sector with diagonal shifts canceled."""
    L=len(matrix)
    full=np.zeros((L+2,L+2))
    full[2:,2:]=matrix
    full[0,0]=source**2*inverse[0]
    full[1,1]=receiver**2*inverse[0]
    full[0,2]=full[2,0]=source
    full[1,2+d]=full[2+d,1]=receiver
    energies,states=np.linalg.eigh(full)
    h=-source*receiver*inverse[d]
    gap=float(energies[1]-energies[0])
    coherence=float(2*states[0,0]*states[1,0])
    assert abs(gap/(2*abs(h))-1)<.0001 and coherence>.9998
    return {"source_countershift":float(full[0,0]),"sink_countershift":float(full[1,1]),
            "exact_lower_two":energies[:2].tolist(),"measured_half_gap":gap/2,
            "half_gap_over_abs_static_exchange":gap/(2*abs(h)),
            "lower_state_open_coherence":coherence}


def propagation(cfg,k,weight):
    L=cfg["cell_count"]
    hop=cfg["ring_hopping"]
    gap=cfg["gap_intercept"]+k*cfg["gap_per_bit"]
    g=cfg["exchange_amplitude"]
    pairs=math.comb(cfg["mobile_bits"],2)
    eye=np.eye(L)
    matrix=(gap+2*hop)*eye-hop*(np.roll(eye,1,axis=0)+np.roll(eye,-1,axis=0))
    inverse=np.linalg.solve(matrix,eye[:,0])
    vals,vecs=np.linalg.eigh(matrix)
    r=2*hop/(gap+2*hop+math.sqrt(gap*(gap+4*hop)))
    qs=[2*math.pi*j/L for j in range(L)]
    levels=[gap+2*hop*(1-math.cos(q)) for q in qs]
    rows=[]
    for d in cfg["sink_distances"]:
        resolvent=float(inverse[d])
        exact=(r**d+r**(L-d))/((1-r**L)*math.sqrt(gap*(gap+4*hop)))
        assert abs(exact-resolvent)<2e-14
        clock=[]
        for tau in cfg["free_times"]:
            unitary=sum(cmath.exp(1j*(q*d-e*tau)) for q,e in zip(qs,levels))/L
            from_real_space=np.sum(vecs[d]*vecs[0]*np.exp(-1j*tau*vals))
            assert abs(unitary-from_real_space)<1e-13
            amplitude=weight*unitary/(pairs**2)
            pplus=abs(1+amplitude)**2/4
            pminus=abs(1-amplitude)**2/4
            assert abs(pplus-pminus-amplitude.real)<2e-16
            clock.append({"tau":tau,"U_d0":[unitary.real,unitary.imag],
                          "two_success_and_target":abs(amplitude)**2,
                          "referenced_amplitude":[amplitude.real,amplitude.imag],
                          "Ramsey_joint_plus":pplus,"Ramsey_joint_minus":pminus})
        na,nb=cfg["initial_open_lengths"]
        lines=resolved_lines(matrix,inverse,d,g*(na-k)*math.sqrt(k),g*nb*math.sqrt(k))
        rows.append({"separation":d,"positive_static_G":resolvent,
                     "second_order_H_fi":-g*g*weight*resolvent,"clock":clock,
                     "length_selected_spectroscopy":lines})
    return {"k":k,"gap":gap,"infinite_chain_decay_length":-1/math.log(r),"samples":rows}


def previous_calibration(relative_path):
    spec=importlib.util.spec_from_file_location("old_cycles",HERE/relative_path)
    historical=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(historical)
    cycle=(1,2,3,4,5,0)
    pairs=list(itertools.combinations(range(6),2))
    counts=Counter(historical.cycle_lengths(move(cycle,pair)) for pair in pairs)
    assert counts==historical.counts_one_rep((6,))
    hits=sum(historical.cycle_lengths(move(move(cycle,p),q))==(1,2,3)
             for p in pairs for q in pairs)
    # The initial and final conjugacy classes both have 120 representatives.
    assert hits==72 and math.isclose((hits/len(pairs)**2)**2,.1024)
    return hits


def calculate(cfg):
    na,nb=cfg["initial_open_lengths"]
    assert na+nb==cfg["mobile_bits"]
    k1,k2=cfg["emitted_lengths"]
    paths=[audit_paths(na,nb,k) for k in (k1,k2)]
    double=((nb-k2)/(na-k2))/((nb-k1)/(na-k1))
    assert abs(double-1.2)<1e-14
    propagation_rows=[propagation(cfg,row["emitted_length"],row["single_ring_path_weight"])
                      for row in paths]
    return {"old_3144_two_step_weight":previous_calibration(cfg["old_gate"]),
            "bits":na+nb,"markers":2,"number_of_control_terms":math.comb(na+nb,2),
            "single_emission_vertices_over_g":{
                str(k):[math.sqrt(k)*(s-k) for s in (na,nb)] for k in (k1,k2)},
            "length_double_ratio":double,"blind_and_filtered_paths":paths,
            "ring_carrier":propagation_rows,
            "different_exchange_final_states_ratio_at_d2":
                propagation_rows[1]["samples"][1]["second_order_H_fi"]/
                propagation_rows[0]["samples"][1]["second_order_H_fi"]}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,float):
        return math.isclose(a,b,rel_tol=3e-9,abs_tol=2e-13)
    return a==b


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    result=calculate(cfg)
    target=HERE/"results.json"
    if parser.parse_args().check:
        assert same(result,json.loads(target.read_bytes()))
        print("3329 marked-chain paths, closed-ring propagation and signed exchange verified")
    else:
        target.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
