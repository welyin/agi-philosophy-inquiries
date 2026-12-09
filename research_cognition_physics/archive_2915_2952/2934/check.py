"""Real Ramsey transport observables, circular closure, shared-reference freedom and echo."""
import argparse
import cmath
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
TAU = 2*math.pi


def wrap(x):
    return math.remainder(x, TAU)


def contrast(a):
    c, err = a["fringe_contrast"], a["fringe_contrast_error"]
    lo = [max(0., x-d) for x,d in zip(c,err)]
    hi = [min(1., x+d) for x,d in zip(c,err)]
    return dict(central_changes_from_static=[round(x-c[0],12) for x in c[1:]],
                physically_clipped_one_reported_width=list(map(list,zip(lo,hi))),
                common_interval_at_one_reported_width=[round(max(lo),12),round(min(hi),12)])


def closure(a):
    y1,y50 = a["static_referenced_offsets_rad"]
    s1,s50 = a["last_digit_errors_rad"]
    _,two,hundred = a["directly_reported_links"]
    size = hundred//two
    assert len(a["directly_reported_links"])==3 and two==a["paired_links_per_roundtrip"]
    predicted = (size*y1)%TAU
    residue = wrap(y50-predicted)
    dist = abs(residue)
    digit = size*s1+s50
    assert abs(cmath.phase(cmath.exp(1j*y50)/cmath.exp(1j*y1)**size)-residue)<5e-14
    assert dist>digit
    # True stationary phase is zero by convention; errors are added to raw fitted phases.
    # A shared stationary phase is subtracted twice with different integer weights.
    e = dist/(2*size)
    sign = math.copysign(1.,residue)
    e0, e2, e100 = sign*e, -sign*e, sign*e
    true1 = y1-(e2-e0)
    true50 = y50-(e100-e0)
    assert abs(wrap(true50-size*true1))<2e-14
    relative = dist/(1+size)
    assert abs(wrap(y50-sign*relative -size*(y1+sign*relative))) < 3e-14
    # If the two moving schedules share one unknown phase offset, 49 distinct slopes fit.
    slopes = [(y50-y1+TAU*j)/(size-1) for j in range(size-1)]
    future = []
    for phi in slopes:
        offset = y1-phi
        assert abs(wrap(size*phi+offset-y50))<7e-14
        future.append((2*phi+offset)%TAU)
    sorted_phi = sorted(future)
    steps = np.diff(sorted_phi+[sorted_phi[0]+TAU])
    assert np.allclose(steps,TAU/(size-1))
    return dict(training_offset=y1, holdout_offset=y50, predicted_mod_2pi=predicted,
                signed_circular_residual=residue, modulus_of_phasor_difference=2*math.sin(dist/2),
                drift_combination_Hz_equivalent=residue/(TAU*a["ramsey_time_s"]),
                max_last_digit_linear_sum=digit,
                worst_case_one_reported_width_distance_lower=dist-digit,
                equal_bound_per_relative_angle_sharp=relative, equal_bound_per_raw_fringe_sharp=e,
                relative_bound_Hz=relative/(TAU*a["ramsey_time_s"]),
                raw_fringe_bound_Hz=e/(TAU*a["ramsey_time_s"]),
                raw_fringe_bound_witness=[e0,e2,e100],
                available_time_for_other_operations_s=[a["ramsey_time_s"]-k*a["one_link_time_s"]
                                                       for k in a["directly_reported_links"]],
                common_moving_offset_slope_branch_count=len(slopes),
                possible_four_link_offsets_spacing=TAU/(size-1),
                sample_four_link_offsets=future[:3])


def echo(b):
    # An independent identity valid for any common real integrals, checked in Hilbert space.
    xgate = np.array([[0.,1.],[1.,0.]])
    theta_values = [0.4, -1.31, 7.02]
    for theta in theta_values:
        phase = np.diag(np.exp(1j*np.array([-1,1])*theta/2))
        assert np.linalg.norm(phase@xgate@phase-xgate)<3e-15
    route = {}
    for ions in ["one_ion","two_ions"]:
        (x,sx),(y,sy) = b["horizontal_vertical_recooling_quanta_"+ions]
        route[ions] = dict(vertical_minus_horizontal_quanta=y-x,
                           minimum_absolute_difference_at_five_reported_widths=max(0.,abs(y-x)-5*(sx+sy)),
                           sigma_if_independent=math.hypot(sx,sy))
    return dict(integral_cancellation_exact_in_declared_model=True,
                contrast=contrast(b), recooling_route_difference=route)


def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:
            compare(x[k],y[k])
    elif isinstance(x,list):
        assert len(x)==len(y)
        for i,j in zip(x,y):
            compare(i,j)
    else:
        assert math.isclose(x,y,rel_tol=2e-12,abs_tol=5e-14),(x,y)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--check",action="store_true")
    group.add_argument("--write",action="store_true")
    args = p.parse_args()
    inp = json.loads((HERE/"inputs.json").read_bytes())
    result = dict(phase=closure(inp["akhtar"]), visibility=contrast(inp["akhtar"]),
                  independent_echo=echo(inp["blakestad"]))
    dest = HERE/"results.json"
    if args.write:
        dest.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    else:
        compare(result,json.loads(dest.read_bytes()))
        print("2934: real transport closure, sharp shared-reference bounds, echo and heating verified")
