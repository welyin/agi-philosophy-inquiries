"""Finite-time local exchange with a verified, one-sided, or unread phase sign."""
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import math

import numpy as np


HERE = Path(__file__).resolve().parent
X = np.array([[0,1],[1,0]],complex)
Y = np.array([[0,-1j],[1j,0]],complex)
Z = np.diag([1.,-1.])
IDENTITY = np.eye(2)


def spin(block):
    return np.array([np.trace(block @ m).real for m in (X,Y,Z)])


def pulse(angle):
    # angle is the Bloch-vector angle; transition probability is sin^2(angle/2).
    return math.cos(angle/2)*IDENTITY-1j*math.sin(angle/2)*X


def fixed_norm(a, b, angle):
    return math.sqrt(a*a+b*b+2*a*b*math.cos(angle))


def optimal(vectors, theta):
    a,b = (np.linalg.norm(v) for v in vectors)
    overlap = float(vectors[0] @ vectors[1])
    phi = math.acos(np.clip(overlap/(a*b),-1,1))
    blind = np.linalg.norm(sum(vectors))
    known = lambda span: (fixed_norm(a,b,max(phi-span,0))-blind)/2
    low = math.cos(min(math.pi,theta))
    corners = [(u,v,np.linalg.norm(u*vectors[0]+v*vectors[1]))
               for u,v in itertools.product((1.,low), repeat=2)]
    u,v,winner = max(corners, key=lambda row:row[2])
    # A common input unitary maps the winning direction to the laboratory Z.
    axis = (u*vectors[0]+v*vectors[1])/winner
    pole = np.array([0.,0.,1.])
    rot_axis = np.cross(axis,pole)
    psi = math.acos(float(np.clip(axis@pole,-1,1)))
    if np.linalg.norm(rot_axis)<1e-10:
        rot_axis = np.array([0.,1.,0.])
    rot_axis /= np.linalg.norm(rot_axis)
    gen = sum(k*m for k,m in zip(rot_axis,(X,Y,Z)))
    prep = math.cos(psi/2)*IDENTITY-1j*math.sin(psi/2)*gen
    obtained = 0.
    for coeff,r in zip([u,v],vectors):
        angle = math.acos(np.clip(coeff,-1.,1.))
        traceless = sum(k*m/2 for k,m in zip(r,(X,Y,Z)))
        r0 = prep @ traceless @ prep.conj().T
        for sign in (-1,1):
            unit = pulse(sign*angle)
            obtained += np.trace(Z @ unit @ r0 @ unit.conj().T).real/2
    assert abs(obtained-winner)<1e-10
    return {"theta":theta,"signed_gain":known(2*theta),"positive_only_gain":known(theta),
            "sealed_sign_gain":max(0.,(winner-blind)/2),
            "sealed_sign_best_cosines":[u,v]}


def rounded(v):
    if isinstance(v, dict):
        return {k:rounded(x) for k,x in v.items()}
    if isinstance(v,(tuple,list,np.ndarray)):
        return [rounded(x) for x in v]
    if isinstance(v,(float,np.floating)):
        return float(format(v,".9g")) if abs(v)>1e-13 else 0.
    return v


def run():
    old = json.loads((HERE.parent/"1981"/"results.json").read_bytes())
    blocks = np.asarray(old["birth_blocks_in_units_one_over_112"])/112
    h = old["selection_distance"]
    pages = [blocks[0]+(1-h)*blocks[1], h*blocks[1]]
    vectors = [spin(m[1:3,1:3]) for m in pages]
    a,b = [np.linalg.norm(r) for r in vectors]
    overlap = float(vectors[0]@vectors[1])
    blind = np.linalg.norm(sum(vectors))
    b0 = sum(m[3,3]+np.trace(m[1:3,1:3])/2 for m in pages)+blind/2
    phi = math.acos(overlap/(a*b))
    omega=.5
    assert -min(a*a,b*b)<overlap<0
    onset = math.acos(-1-2*overlap/min(a*a,b*b))
    deadline = 3.
    arrival = [1.5,2.,2.5,3.,3.5]
    rows = []
    for t in arrival:
        row = optimal(vectors,omega*max(0.,deadline-t))
        row["arrival"] = t
        rows.append(row)
    ref = rows[1]
    assert abs(ref["signed_gain"]-.057652192)<5e-8
    assert ref["sealed_sign_gain"]<1e-13
    assert abs(b0+optimal(vectors,math.pi)["signed_gain"]-
               old["record_scenarios"]["fresh"]["probability_B_high_after"])<1e-10
    # Explicit sign memory is a degenerate conserved 2-level system. A tagged inverse
    # cancels it exactly, although its reduced forward channel depends on its marginal.
    forward = pulse(math.pi/2)
    calibration = []
    for s in [-1.,1.]:
        tagged = pulse(s*math.pi/2)
        assert np.linalg.norm(tagged.conj().T@tagged-IDENTITY)<1e-12
        calibration.append(abs((forward@tagged)[0,0])**2)
    assert np.allclose(calibration,[1.,0.])
    gap = old["retuned_local_gap"]
    return rounded({"page_response_h":h,"vectors_weighted":vectors,
                    "bloch_lengths":[a,b],"angle_between_page_vectors":phi,
                    "omega_Bloch_radians_per_tick":omega,"deadline":deadline,
                    "blind_optimal_B_high":b0,"local_energy_per_quantum":gap,
                    "deadline_comparison":rows,"hidden_onset_theta":onset,
                    "hidden_onset_remaining_time":onset/omega,
                    "unrestricted_duration":optimal(vectors,math.pi),
                    "calibrator_same_address_return_for_negative_positive":calibration,
                    "half_swap_time":math.pi/(2*omega),
                    "phase_bias_error_bound_per_abs_mean_sign_at_arrival2":
                        (a+b)*math.sin(ref["theta"])/2,
                    "arrival2_local_energy_over_blind":{
                        key:ref[key]*gap for key in ("signed_gain","positive_only_gain","sealed_sign_gain")}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(run(),ensure_ascii=False,indent=2)+"\n").encode()
    file = HERE/"independent_results.json"
    if args.check:
        assert file.read_bytes().replace(b"\r\n",b"\n")==data
    else:
        file.write_bytes(data)
    print("1982 independent",hashlib.sha256(data).hexdigest()[:12])
