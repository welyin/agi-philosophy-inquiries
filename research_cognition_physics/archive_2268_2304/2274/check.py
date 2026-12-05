"""Exact two-swap certificate and full nine-spin, optionally thermal, experiment."""
import argparse
from fractions import Fraction
import hashlib
from itertools import combinations, product
import json
import math
from pathlib import Path
import runpy

import numpy as np

HERE=Path(__file__).resolve().parent


def swapped(word,edge):
    i,j=edge
    return word ^ ((1<<i)|(1<<j)) if (word>>i ^ word>>j)&1 else word


def pulse(state,edge,angle):
    perm=[swapped(w,edge) for w in range(state.shape[0])]
    return math.cos(angle)*state-1j*math.sin(angle)*state[perm]


def pair_basis():
    # Order uses the lower indexed site as the low bit of this pair.
    return np.array([[0,1,-1,0],[0,1,1,0],[1,0,0,0],[0,0,0,1]],float)/np.array([math.sqrt(2),math.sqrt(2),1,1])[:,None]


def make_material(cfg):
    root=cfg["initial_root_site"]
    pairs=[(left,right) for left,center,right in cfg["nodes_outer_left_center_outer_right"]]
    pair_states=pair_basis()
    words=np.arange(512,dtype=int)
    choices=list(product(range(4),repeat=4))
    factors=np.ones((512,len(choices)))
    for n,(i,j) in enumerate(pairs):
        code=((words>>i)&1)+2*((words>>j)&1)
        factors*=pair_states[np.array(choices)[:,n][None,:],code[:,None]]
    states=[factors*(((words>>root)&1)==b)[:,None] for b in (0,1)]
    theta=math.atan(math.sqrt(2))
    for left,center,right in cfg["nodes_outer_left_center_outer_right"]:
        states=[pulse(pulse(v,(left,center),theta),(center,right),math.pi-theta) for v in states]
    return states,np.array(choices)


def exact_two_gate_certificate(v,word):
    # v contains the 512 integer amplitudes, in units of 1/36.
    edges=list(combinations(range(9),2))
    tight=0
    for e1,e2 in product(edges,repeat=2):
        a,b,c,d=[int(v[k]) for k in (word,swapped(word,e1),swapped(word,e2),swapped(swapped(word,e2),e1))]
        # For u=cos(theta1)^2 maximise over pulse 2 by a real Gram matrix.
        # Test both diagonals and determinant of 4096*I-15*Gram, exactly.
        assert max(a*a,b*b,c*c,d*d)*15<=4096
        x0,x1=4096-15*b*b,-15*(a*a-b*b)
        y0,y1=4096-15*d*d,-15*(c*c-d*d)
        cross=225*(b*c-a*d)**2
        k0=x0*y0
        k1=x0*y1+x1*y0-cross
        k2=x1*y1+cross
        values=[Fraction(k0),Fraction(k0+k1+k2)]
        if k2>0 and 0 < -k1 < 2*k2:
            values.append(Fraction(4*k2*k0-k1*k1,4*k2))
        assert min(values)>=0
        tight+=min(values)==0
    return len(edges)**2,tight


def root_supply():
    old=runpy.run_path(str(HERE.parent/"../archive_2198_2240/2229"/"material_preparation_check.py"))
    tree=old["module"]("actual_birth",HERE.parent/"../archive_2198_2240/2221"/"check.py")
    enc=tree.birth_encoder()
    words=[old["split_column"](enc,r,4) for r in (0,1)]
    assert abs(words[0][1]-words[1][1])<1e-12
    swap=old["swap"]
    eye=np.eye(16)
    casimir=sum(swap(i,j) for i,j in combinations(range(4),2))
    p0=(casimir-2*eye)@(casimir-6*eye)/12
    theta=math.atan(math.sqrt(2))
    transform=old["phase_swap"](swap(0,2),-theta)@old["phase_swap"](swap(0,1),theta)
    target=None
    for r,(text,phase) in enumerate(words):
        a,b,c,d=[text[i:i+4] for i in range(0,16,4)]
        assert d+c==old["split_column"](enc,r,3)[0]
        for word in (a,b):
            pair_block=transform@p0[:,int(word,2)]
            assert np.isclose(np.vdot(pair_block,pair_block),1/3)
            for edge in ((1,2),(0,3)):
                assert np.allclose(swap(*edge)@pair_block,-pair_block)
            if target is None:
                target=pair_block
            assert np.allclose(target,pair_block)
    return 1/9


def main():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    old=runpy.run_path(str(HERE/cfg["parent_script"]))
    ternary,_=old["evaluate_word"](3)
    tree=np.kron(np.kron(ternary,ternary),ternary)@ternary
    word=int(cfg["plus_word"],2)
    integer=np.rint(tree[:,1]*36).astype(int)
    assert np.allclose(integer,36*tree[:,1]) and max(abs(integer))==16
    counts,tight=exact_two_gate_certificate(integer,word)
    e1,e2=cfg["extra_edges"]
    angles=np.array(cfg["fixed_angles_units_of_pi"])*math.pi
    v=pulse(pulse(tree,e1,angles[0]),e2,angles[1])
    assert np.allclose(v.conj().T@v,np.eye(2))
    assert np.allclose(v[511-word,0],v[word,1])
    fixed=abs(v[word,1])**2
    assert np.isclose(fixed,(22+7*math.sqrt(3))/162)
    opt=pulse(pulse(tree,e1,math.acos(math.sqrt(7/15))),e2,math.atan(1/math.sqrt(14)))
    assert np.isclose(abs(opt[word,1])**2,256/1215)
    rev=pulse(pulse(tree,e2,angles[1]),e1,angles[0])
    first=pulse(tree,e1,angles[0])
    perm=[swapped(i,e1) for i in range(512)]
    assert np.allclose(abs(first)**2,(abs(tree)**2+abs(tree[perm])**2)/2)
    assert np.allclose(v[[511-word,word],:],v[word,1]*np.eye(2))
    dephased=0
    for sign in (-1,1):
        sector=(first+sign*first[perm])/2
        dephased+=abs(pulse(sector,e2,angles[1])[word,1])**2
    assert np.isclose(fixed-dephased,2/81)
    bands=[sum(abs(v[w,1])**2 for w in range(512) if ((~w)&word).bit_count()==r) for r in range(6)]
    assert np.isclose(sum(bands),1)
    states,choices=make_material(cfg)
    for r in (0,1):
        phase=np.vdot(tree[:,r],states[r][:,0])
        assert np.isclose(abs(phase),1) and np.allclose(states[r][:,0],phase*tree[:,r])
        if r==0:
            first_phase=phase
        else:
            assert np.isclose(phase,first_phase)
    rates=[]
    for r in (0,1):
        t=pulse(pulse(states[r],e1,angles[0]),e2,angles[1])
        probs=abs(t[word if r else 511-word])**2
        defects=np.sum(choices!=0,axis=1)
        rates.append([np.mean(probs[defects==i]) for i in range(5)])
    assert np.allclose(*rates) and np.isclose(rates[0][0], fixed)
    coeff=rates[0]

    def rate(q):
        return sum(math.comb(4,r)*q**(4-r)*(1-q)**r*coeff[r] for r in range(5))

    q=1/(1+3*math.exp(-cfg["independent_thermal_pair_example_beta_gap"]))
    assert all(coeff[i]>coeff[i+1] for i in range(4))
    low,high=0.,1.
    for _ in range(54):
        mid=(low+high)/2
        if rate(mid)>.2:
            high=mid
        else:
            low=mid
    supplied=root_supply()
    return {"baseline":16/81,"single_pulse_upper":16/81,"exact_two_pulse_upper":256/1215,
            "fixed_word_and_logical_Choi_overlap_squared":fixed,
            "ordered_two_edge_words_checked":counts,"words_attaining_two_pulse_bound":tight,
            "fixed_phase_reversed_order_probability":abs(rev[word,1])**2,
            "hidden_invariant_swap_parity_probability":dephased,
            "fixed_probability_minus_hidden_parity":fixed-dephased,
            "paired_defect_probability_r_0_to_4":bands[:5],
            "fixed_pure_lower_bound_with_two_pulse_area_errors":
                (math.sqrt(fixed)-2*cfg["per_extra_pulse_area_error_rad"])**2,
            "four_input_pairs_from_one_sixteen_leaf_success":supplied,
            "one_tree_issued_then_word_pass":supplied*fixed,
            "independent_thermal_pairs":{"p_correct_by_number_of_triplet_pairs":coeff,
                "singlet_probability":q,"word_probability_all_attempts":rate(q),
                "same_pair_marginals_all_singlets_or_all_triplets":q*coeff[0]+(1-q)*coeff[4],
                "threshold_singlet_probability_for_one_fifth":high,
                "threshold_beta_gap_for_one_fifth":math.log(3*high/(1-high))}}


def clean(value):
    if isinstance(value,dict):
        return {k:clean(v) for k,v in value.items()}
    if isinstance(value,list):
        return [clean(v) for v in value]
    return round(float(value),11) if isinstance(value,(float,np.floating)) else value


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    encoded=json.dumps(clean(main()),indent=2,sort_keys=True)+"\n"
    output=HERE/"results.json"
    if parser.parse_args().check:
        if output.read_text(encoding="utf-8")!=encoded:
            raise SystemExit("2274 results differ")
    else:
        output.write_text(encoded,encoding="utf-8",newline="\n")
    print("2274 main PASS "+hashlib.sha256(encoded.encode()).hexdigest()[:12])
