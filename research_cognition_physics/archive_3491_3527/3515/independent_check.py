"""Crossed physical rotations with a retained path reference and full integer multiplet."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"independent_inputs.json").read_bytes())
SIGMA = np.array([[[0,1],[1,0]], [[0,-1j],[1j,0]], [[1,0],[0,-1]]])


def rotations(axis, angle):
    x,y,z = axis
    half = math.cos(angle/2)*np.eye(2)-1j*math.sin(angle/2)*(axis@SIGMA.reshape(3,4)).reshape(2,2)
    cross = np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    vector = np.eye(3)+math.sin(angle)*cross+(1-math.cos(angle))*(cross@cross)
    return half,vector


def relative(alpha,beta,axis_angle):
    a = np.array([1.,0,0])
    b = np.array([math.cos(axis_angle),math.sin(axis_angle),0])
    wa = rotations(a,alpha)
    wb = rotations(b,beta)
    result = []
    for ax, by in zip(wa,wb):
        forward, backward = by@ax, ax@by
        result.append(backward.conj().T@forward)
    return result


def real_range(matrix):
    eig = np.linalg.eigvalsh((matrix+matrix.conj().T)/2)
    return [float(eig[0]),float(eig[-1])]


def run():
    paper = CFG["paper1975"]
    cfg = CFG["crossed_protocol"]
    k = paper["effective_path_cm"]*paper["lambda_angstrom"]
    obs = paper["measured_period_G"]
    uncertainty = paper["period_width_G"]
    measured = paper["reported_B_length_times_lambda"]
    expected = paper["calculated_B_length_times_lambda"]
    d, a = cfg["common_pulse_angle_tolerance_rad"],cfg["common_orthogonality_tolerance_rad"]
    dphase = cfg["residual_reference_phase_rad"]
    vis = cfg["minimum_measured_visibility"]
    err = 2*cfg["per_arm_operation_norm_error"]
    max_scalar = 1-2*math.cos(d/2)**4*math.cos(a)**2
    eta = math.acos(-max_scalar)
    p_half_max = (1-vis*(math.cos(eta+dphase)-err))/2
    p_int_min = (1+vis*(math.cos(2*eta+dphase)-err))/2
    n = cfg["detected_independent_events"]
    def reverse_tail(p, accepted):
        return sum(math.comb(n,j)*p**j*(1-p)**(n-j) for j in accepted)
    probability_error = [reverse_tail(p_half_max,range(n//2,n+1)),
                         reverse_tail(p_int_min,range(n//2))]
    examples = {}
    for axis in cfg["held_axis_angles_deg"]:
        g,v=relative(math.pi,math.pi,math.radians(axis))
        d0=math.cos(2*math.radians(axis))
        assert abs(g.trace()/2-d0)<1e-14 and abs(v.trace()/3-(4*d0*d0-1)/3)<1e-14
        examples[axis] = dict(spinor=(1+d0)/2,unpolarized_integer=(1+v.trace()/3)/2)
    aa,bb,cc=cfg["finite_error_example_rad"]
    g,v=relative(math.pi+aa,math.pi+bb,math.pi/2+cc)
    h=math.sin((math.pi+aa)/2)**2*math.sin((math.pi+bb)/2)**2*math.cos(cc)**2
    assert np.allclose(real_range(g),1-2*h,atol=1e-14)
    ideal,_=relative(math.pi,math.pi,math.pi/2)
    doubled=np.kron(ideal,ideal)
    assert np.allclose(doubled,np.eye(4),atol=1e-14)
    return dict(paper1975=dict(predicted_period_using_mapped_field_G=expected/k,
        field_coefficient_from_period_and_length=k*obs,period_only_range=[k*(obs-uncertainty),k*(obs+uncertainty)],
        reported_fraction_of_prediction=measured/expected, field_length_increase_for_central_match=expected/measured-1,
        required_cm_for_central=expected/(paper["lambda_angstrom"]*obs),
        required_field_lengths_cm_given_period_only={
            str(mult):[expected*mult/(4*paper["lambda_angstrom"]*field) for field in (obs+uncertainty,obs-uncertainty)]
            for mult in (2,4)}),
        worst_case=dict(su2_eigenphase_departure_from_minus_identity=eta,spinor_plus_port_max=p_half_max,
            integer_l1_plus_port_min=p_int_min,binomial_misclassification_upper=probability_error),
        held_axis_ideal_plus_port={str(k):v for k,v in examples.items()},
        finite_pulse_example_real_fringe_range=dict(spinor=real_range(g),integer_l1=real_range(v)),
        crossed_with_a_second_rotated_spinor_real_range=real_range(doubled))


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=2e-12,rel_tol=1e-9)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    path=HERE/"independent_results.json"
    results=run()
    if args.check:
        assert same(results,json.loads(path.read_bytes())), "3515 independent results mismatch"
        print("3515 independent check passed")
    else:
        path.write_text(json.dumps(results,indent=2)+"\n", encoding="utf8")
