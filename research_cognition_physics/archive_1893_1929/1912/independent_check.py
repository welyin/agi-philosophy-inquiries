"""Spin-blind flavour checks with crossed material sources and destructive count gates."""

import argparse
import hashlib
import itertools
import json
import math
from fractions import Fraction as F
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def reduce_spin(rho):
    d=len(rho)//2
    return np.trace(rho.reshape(d,2,d,2),axis1=1,axis2=3)


def test_twirl():
    x=np.array([[0,1],[1,0]])
    z=np.diag([1,-1])
    ops=(np.eye(2),x,1j*x@z,z)
    # Each spin is entangled with other degrees. Neither input factors.
    a=np.array([1,1j,2,0,1,-1j],complex)
    b=np.array([1,0,1j,2,-1,1j],complex)
    rho=np.outer(a,a.conj())/np.vdot(a,a)
    sigma=np.outer(b,b.conj())/np.vdot(b,b)
    overl=0.
    for u in ops:
        v=np.kron(np.eye(3),u)
        overl+=np.trace(rho@v@sigma@v.conj().T).real/4
    expected=np.trace(reduce_spin(rho)@reduce_spin(sigma)).real/2
    assert abs(overl-expected)<1e-15


def tritter(weights):
    """Antisymmetrize three independent internal configurations at the measured output."""
    b=np.array([[1,1],[1,-1]])/math.sqrt(2)
    u1,u2=np.eye(3),np.eye(3)
    u1[1:,1:]=b
    u2[:2,:2]=b
    u=u2@u1
    assert np.allclose(abs(u[0])**2,[.5,.25,.25])
    born=0.
    for labels in itertools.product(range(3),repeat=3):
        single_particle_columns=np.eye(3)[:,labels]*u[0]
        born+=math.prod(weights[i] for i in labels)*abs(np.linalg.det(single_particle_columns))**2
    return born


def run():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8-sig"))
    weights=cfg["example_born_schmidt_probabilities"]
    assert weights==[.4,.4,.2]
    test_twirl()
    purity=sum(p*p for p in weights)
    m3=sum(p**3 for p in weights)
    ready=F(4,729)
    old=json.loads((HERE/"../../archive_1818_1854/1849/results.json").read_text(encoding="utf-8-sig"))
    assert abs(float(ready)-old["original_rate_one_triple"])<5e-11
    gate_err=.002
    eta=.005  # Trace distance (half the trace norm) from the certified current template.
    ps=.5+purity/4
    pc=.5+1/12
    p_upper=4*(ps+gate_err-.5)
    weight_floor=3*(4*(pc-gate_err-.5)-eta)
    min_eig=(weight_floor-math.sqrt(6*p_upper-2*weight_floor**2))/3
    assert 0.12<min_eig<.2
    pair=np.diag(np.sqrt(weights)).reshape(-1)
    coherent=np.outer(pair,pair)
    logged=np.diag(pair*pair)
    pair_scores=[np.trace(s@s).real/4 for s in (coherent,logged)]
    assert pair_scores[0]-gate_err > p_upper/2
    P3=1-3*purity+2*m3
    triple=tritter(weights)
    assert abs(triple-P3/32)<1e-14 and abs(tritter([.5,.5,0]))<1e-15
    # Spin-hidden separable example with two flavours: same total purity as the three pure-spin lines.
    spin_up=(1+math.sqrt(4*purity-1))/2
    full_two=np.kron(np.eye(2)/2,np.diag([spin_up,1-spin_up]))
    assert abs(np.trace(full_two@full_two)-purity)<1e-14
    return {"timelike_pair_test_s":72,"one_sample_rate":str(ready),"input_flavour_weights":weights,
            "spin_unresolved_two_flavour_competitor_up_population":spin_up,
            "spin_randomized_odd_probabilities":{"same_source":ps,"all_bright_cross_current":pc,
                              "all_dark_cross_current":.5,"two_flavour_competitor_self":.625},
            "bounded_cross_certificate":{"odd_probability_total_error":gate_err,"current_template_trace_distance":eta,
                    "purity_ceiling":p_upper,"bright_and_matched_weight_floor":weight_floor,
                    "each_of_three_unnormalized_weights_floor":min_eig},
            "two_arms_pair_products_after_two_independent_spin_twirls":{
                "pure_pair":float(pair_scores[0]),"logged_pair":float(pair_scores[1]),
                "upper_bound_if_pair_Schmidt_number_at_most_two_at_registered_error":p_upper/2},
            "destructive_three_rail":{"purity":purity,"third_moment":m3,"six_times_third_elementary_symmetric":P3,
                    "all_to_first_qualified_probability":triple,"all_nine_ancestor_trials_probability":float(ready**3)*triple,
                    "absorber_invariant_mass_squared_for_full_capture":90+54*math.sqrt(2),
                    "new_recoil_shell_requires_k":9,"lower_rank_output":0.}}


def portable(value):
    if isinstance(value,float):
        return float(format(value,".11g"))
    if isinstance(value,dict):
        return {k:portable(v) for k,v in value.items()}
    if isinstance(value,list):
        return [portable(v) for v in value]
    return value


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    output=portable(run())
    wire=json.dumps(output,indent=2)+"\n"
    target=HERE/"independent_results.json"
    if parser.parse_args().check:
        assert json.loads(target.read_text(encoding="utf-8"))==output
    else:
        target.write_text(wire,encoding="utf-8")
    print("1912 independent",hashlib.sha256(wire.encode()).hexdigest()[:12])
