"""Exact tensor contractions and robust joint thresholds for delivered six-slot matter."""
import argparse
import itertools
import json
import math
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parent


def load(path):
    return json.loads((BASE/path).read_text(encoding="utf-8-sig"))


def invariant(order):
    # Gaussian even moments build the symmetric real metric tensor, independently
    # of a closed-form projection coefficient or irreducible-representation table.
    tensor=np.zeros((3,)*order)
    for indices in itertools.product(range(3), repeat=order):
        counts=[indices.count(i) for i in range(3)]
        if all(n%2==0 for n in counts):
            tensor[indices]=math.prod(math.prod(range(1,n,2)) for n in counts)
    return tensor/np.linalg.norm(tensor.ravel())


def calculate():
    cfg=load("inputs.json")
    converter=load(cfg["converter"])
    cargo=load(cfg["thermal_histories"])["cases"]
    n=cfg["active_slots"]
    dim=math.comb(n+2,2)
    delta, w4, w6=(invariant(k) for k in (2,4,6))
    contraction=np.tensordot(delta,w6,axes=((0,1),(0,1)))
    pq=float(np.vdot(contraction,contraction).real)
    assert abs(pq-7/15)<2e-14
    assert np.linalg.norm(contraction-math.sqrt(pq)*w4)<1e-14
    so=[l*(l+1)/2 for l in range(0,n+1,2)]
    su=n + n*(n-1)/4
    nonzero=so[1:]+[su]
    times=[math.pi/c for c in nonzero]
    response=lambda c: abs(math.prod((1+np.exp(-1j*c*t))/2 for t in times))**2
    assert abs(response(0)-1)<1e-14 and all(response(c)<1e-27 for c in nonzero)
    q=1/3
    phases=[2*math.pi*orient*q + offset for orient,offset in [(2,-math.pi/2),(4,math.pi/2)]]
    bright=math.prod((1-math.cos(phi))/2 for phi in phases)
    reverse=math.prod((1+math.cos(phi))/2 for phi in phases)
    assert abs(bright-reverse-math.sqrt(3)/2)<2e-14
    acquired_error=cfg["prepared_symmetric_state_trace_distance"]+n*converter["calibrated_gate_operator_error_each"]
    zero_clock_fail=len(times)*(cfg["per_clock_diagonal_phase_error"]/2)**2
    one_clock_false=(cfg["per_clock_diagonal_phase_error"]/2)**2
    flag=cfg["arrival_and_clock_flag_error"]
    ends=2*cfg["end_delivery_instrument_error_each"]+cfg["joint_path_record_error"]
    false=flag+ends
    lower_b=(1+cfg["per_path_visibility_lower"]*math.cos(math.pi/6+cfg["per_path_total_phase_error"]))/2
    central_min=(1-zero_clock_fail)/dim-acquired_error-flag
    central_max_su=one_clock_false+acquired_error+flag
    split_min=(1-zero_clock_fail)*pq/dim*lower_b**2-acquired_error-false
    assert 0<false<split_min and 0<central_max_su<central_min
    holdings={}
    for case in cargo:
        gain=1-2*case["flag"]
        err=2*cfg["per_thermal_probability_error"]
        readings={"SO3_split_lower":gain*split_min-err,"centered_groups_split_upper":gain*false+err,
                  "both_orthogonal_groups_prefix_lower":gain*central_min-err,
                  "SU3_prefix_upper":gain*central_max_su+err}
        assert readings["SO3_split_lower"]>readings["centered_groups_split_upper"]
        assert readings["both_orthogonal_groups_prefix_lower"]>readings["SU3_prefix_upper"]
        holdings[case["history"]]=readings
    return {"status":"PASS","symmetric_herald_probability":dim/3**n,
            "entire_symmetric_dimension":dim,"normalized_frequency_spectrum":nonzero,
            "split_projection_given_real_six_singlet":pq,"whole_then_split":pq/dim,
            "two_output_paths_joint_dark_ideal_SO3":pq/dim*bright,
            "both_reference_phases_reversed_SO3":pq/dim*reverse,
            "ideal_full_vs_half_time_ratio":2**n,
            "raw_bounds":{"central_lower_orthogonal":central_min,"central_upper_SU3":central_max_su,
                          "split_bright_lower_SO3":split_min,"charged_false_upper":false},
            "thermal_held_out_bounds":holdings}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,str):
        assert a==b
    else:
        np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-15)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--write",action="store_true")
    ap.add_argument("--check",action="store_true")
    opts=ap.parse_args()
    out=calculate()
    if opts.write:
        with (BASE/"results.json").open("x",encoding="utf-8") as h:
            json.dump(out,h,indent=2)
            h.write("\n")
    if opts.check or not opts.write:
        compare(out,load("results.json"))
    print("2821 six-slot joint neutral delivery PASS")
