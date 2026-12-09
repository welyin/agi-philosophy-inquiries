"""Replay the rounded tungsten/Rb probability intervention and an ensemble test."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def density(ket):
    return np.outer(ket, np.conj(ket))


def distance(rho, sigma):
    return float(np.abs(np.linalg.eigvalsh(rho - sigma)).sum() / 2)


def unitary(angle):
    return np.diag([np.exp(1j * angle), 1.])


def binary_entropy(p):
    return -sum(x * math.log2(x) for x in (p, 1-p) if x)


def ensemble_model(p, phase_p, phase_other):
    psi = np.array([math.sqrt(p), math.sqrt(1-p)])
    perp = np.array([math.sqrt(1-p), -math.sqrt(p)])
    atoms = [density(psi), density(perp)]
    i2 = np.eye(2) / 2
    assert np.allclose(sum(atoms) / 2, i2)
    results = [u @ a @ u.conj().T for u, a in
               zip([unitary(phase_p), unitary(phase_other)], atoms)]
    witness = distance(sum(results)/2, i2)
    predicted = math.sqrt(p*(1-p))*abs(math.sin((phase_p-phase_other)/2))
    assert math.isclose(witness, predicted, abs_tol=1e-14)
    # One fixed (atom, control-label) unitary for both ensembles.
    # The Z ensemble has the same label marginal (half each), assigned
    # to |0>, |1>. Input atom marginals coincide; correlations need not.
    projectors = [np.diag([1.,0.]), np.diag([0.,1.])]
    controlled = sum(np.kron(unitary(phi), label) for phi, label in
                     zip((phase_p, phase_other), projectors))
    def particle_state(joint):
        return np.trace(joint.reshape(2,2,2,2), axis1=1, axis2=3)
    def joint_input(states):
        return sum(np.kron(a, label) for a, label in zip(states, projectors))/2
    x, y = joint_input(atoms), joint_input(projectors)
    assert np.allclose(controlled.conj().T @ controlled, np.eye(4))
    assert np.allclose(particle_state(x), particle_state(y))
    def out(state):
        return particle_state(controlled @ state @ controlled.conj().T)
    assert math.isclose(distance(out(x), out(y)), predicted, abs_tol=1e-14)
    assert np.allclose(particle_state(controlled @ x @ controlled.conj().T), sum(results)/2)
    return {"trace_distance":witness,"joint_input_distance_for_label_example":distance(x,y),
            "minimum_accessible_information_bits":1-binary_entropy((1-witness)/2)}


def calculate(d):
    p, measured, template = map(np.asarray, (d["p_upper"], d["data_phase_rad"],
                                             d["centroid_model_phase_rad"]))
    # Balanced preparation is always the phase reference. No holdout used here.
    delta = template-template[1]
    from_balanced = measured[1]+delta
    fixed_phase = np.full(3,measured[1])
    lam = (measured[0]-measured[1])/delta[0]
    third = measured[1]+lam*delta[2]
    chi_options = {}
    for name, values in [("author_centroid",template),("rounded_phase_interpolation",measured),
                         ("fixed_linear_map",fixed_phase)]:
        chi_options[name] = ensemble_model(float(p[0]), values[0], values[2])
    signal = chi_options["author_centroid"]["trace_distance"]
    design = d["trial_design"]
    gap = design["visibility"]*signal - 2*design["systematic_bound_on_each_difference"]
    assert gap > 0
    cutoff = math.ceil(4*math.log(1/design["one_sided_error"])/gap**2)
    return {"constant_phase_left_right_rad":fixed_phase[[0,2]].tolist(),
            "actual_minus_constant_left_right_rad":(measured-fixed_phase)[[0,2]].tolist(),
            "same_zero_centroid_left_right_rad":from_balanced[[0,2]].tolist(),
            "actual_minus_centroid_left_right_rad":(measured-from_balanced)[[0,2]].tolist(),
            "lambda_from_left_and_balanced":float(lam),
            "right_predicted_with_fitted_lambda_rad":float(third),
            "actual_minus_refitted_right_rad":float(measured[2]-third),
            "left_right_sensitivity_ratio_template":float(abs(delta[0]/delta[2])),
            "phase_controls":chi_options,
            "future_example":{"absolute_probability_gap_including_sys":gap,
                "launches_per_ensemble":cutoff,
                "atomic_state_readout_difference_with_visibility":signal*design["visibility"]}}


def check(a,b):
    if isinstance(b,dict):
        assert a.keys()==b.keys()
        for key in b: check(a[key],b[key])
    elif isinstance(b,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): check(x,y)
    else: assert math.isclose(a,b,rel_tol=1e-10,abs_tol=2e-14),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=calculate(json.loads((ROOT/"inputs.json").read_text(encoding="utf8")))
    if args.check:
        check(out,json.loads((ROOT/"results.json").read_text(encoding="utf8")))
        print("3910 tungsten/Rb holdouts and full tagged-unitary counterexample OK")
    else:
        print(json.dumps(out,indent=2,ensure_ascii=False))
