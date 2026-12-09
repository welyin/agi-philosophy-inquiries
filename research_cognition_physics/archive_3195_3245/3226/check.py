"""Autonomous exchange of an old support-port excitation with a quantum probe."""
import argparse
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
P = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
PREV = runpy.run_path(str(HERE/P["ports_and_states"]))
B = PREV["BRIDGE"]
FORCES = PREV["support_forces"]()
D = len(B["CONFIGS"])


def material(setting):
    h, _, _ = B["path_operators"](math.pi*setting["angle_over_pi"])
    h += np.diag(B["diagonals"](P["background"]))
    e, u = np.linalg.eigh(h)
    f = FORCES[PREV["CFG"]["support_sites"].index(setting["site"])]
    target = setting["target_index"]
    element = (u[:,0]*f) @ u[:,target]
    u[:,target] *= np.sign(element)
    force = u.T @ (f[:,None]*u)
    assert force[0,target] > 0
    return e-e[0], u, force


def coupled(e, f, omega, x):
    h = np.block([[np.diag(e), -x*f],[-x*f,np.diag(e+omega)]])
    return np.linalg.eigh(h)


def auxiliary_energy(states):
    counts = np.array([sum(v>=2 for v in s[:3])+int(s[3]>=3) for s in B["CONFIGS"]])
    return B["GAP"] * np.sum(counts[:,None]*abs(states)**2)


def convert(setting, calibrated_x=None, displacement_scale=1):
    e, u, f = material(setting)
    target = setting["target_index"]
    omega, element = e[target], f[0,target]
    x = displacement_scale * P["device_differential_position"]
    ev, vec = coupled(e,f,omega,x)
    relevant = vec[[target,D]]**2
    pair = sorted(np.argsort(-relevant.sum(axis=0))[:2].tolist())
    split = ev[pair[1]]-ev[pair[0]]
    if calibrated_x is None:
        calibrated_x = split/(2*element)
    planned = 2*calibrated_x*element
    t = math.pi/planned
    launch = [0,D]
    evolved = (vec*np.exp(-1j*ev*t)) @ vec[launch].T
    assert np.linalg.norm(evolved.conj().T@evolved - np.eye(2))<1e-10
    # Subtract ground energy; fix target-state phase by its own force port.
    desired_phase = 1j*np.exp(-1j*omega*t)
    bell_amplitudes = np.array([evolved[s*D,0]+desired_phase.conjugate()*evolved[s*D+target,1]
                                for s in range(2)])
    bell = np.sum(abs(bell_amplitudes)**2)/4
    # A known common phase is physically irrelevant on any initial partner.
    ideal = np.zeros_like(evolved)
    ideal[0,0] = 1
    ideal[target,1] = desired_phase
    common = np.angle(np.trace(ideal.conj().T @ evolved))
    op_error = np.linalg.norm(evolved-np.exp(1j*common)*ideal, ord=2)
    any_overlap = max(0,1-op_error**2/2)**2
    from_excited = evolved[:,1].reshape(2,D)
    probe = omega*np.sum(abs(from_excited[1])**2)
    matter = np.sum(e * np.sum(abs(from_excited)**2, axis=0))
    interaction = -2*x*np.vdot(from_excited[0],f@from_excited[1]).real
    assert abs(probe+matter+interaction-omega)<1e-9
    aux = auxiliary_energy(u@from_excited.T)-auxiliary_energy(u[:,[0]])
    # Reverse transition uses the same amplitude: the real Hamiltonian has a
    # symmetric complex propagator, with the same endpoint preparation convention.
    return {"bare_gap":omega,"bare_force_matrix_element":element,
            "inferred_or_transferred_displacement":calibrated_x,
            "forecast_dressed_doublet_gap":planned,"full_dressed_doublet_gap":split,
            "two_bare_states_overlap_on_selected_eigenstates":relevant[:,pair].sum(axis=1).tolist(),
            "specified_hold_time":t,"probe_to_target_and_probe_reset":abs(evolved[target,1])**2,
            "matter_and_partner_fidelity_after_tracing_probe":bell,
            "any_input_and_partner_joint_fidelity_lower_bound":any_overlap,
            "probe_ground_probability_with_excited_input":np.sum(abs(from_excited[0])**2),
            "interaction_energy_final":interaction,"bare_matter_energy_gain":matter,
            "probe_energy_change":probe-omega,"auxiliary_detuning_energy_change":aux,
            "other_matter_energy_change":matter-aux,
            "joint_ground_probability_for_ground_input":abs(evolved[0,0])**2}


def dispersive(setting, inferred):
    e, _, f = material(setting)
    omega = P["dispersive_probe_gap"]
    vals, states = coupled(e,f,omega,P["device_differential_position"])
    rows = {}
    for i in P["dispersive_matter_indices"]:
        diff = e[i]-e
        denominators = np.r_[diff+omega,diff-omega]
        assert np.min(abs(denominators))>1e-6
        indices = np.argmax(abs(states[[i,i+D]])**2,axis=1)
        assert indices[0] != indices[1]
        leading = inferred**2 * np.sum(f[i]**2*(1/(diff+omega)-1/(diff-omega)))
        observed = vals[indices[1]]-vals[indices[0]]-omega
        rows[str(i)] = {"second_order_probe_shift":leading,"exact_probe_shift":observed,
                        "smallest_bare_spin_flip_detuning":min(abs(denominators)),
                        "bare_state_fidelities_of_two_dressed_states":
                            (states[[i,i+D],indices]**2).tolist()}
    return rows


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):
        return [clean(v) for v in x]
    return float(f"{float(x):.9g}")


def main():
    args=argparse.ArgumentParser()
    args.add_argument("--check",action="store_true")
    options=args.parse_args()
    calibration = convert(P["calibration"])
    inferred = calibration["inferred_or_transferred_displacement"]
    holdout = convert(P["holdout"],inferred)
    scale = math.sqrt(calibration["bare_gap"] / holdout["bare_gap"])
    alternate = convert(P["holdout"],inferred,scale)
    result = clean({"calibration":calibration,"holdout":holdout,
                    "alternative_gap_dependent_displacement_scale":scale,
                    "alternative_transfer_at_original_time":alternate["probe_to_target_and_probe_reset"],
                    "alternative_actual_doublet_gap":alternate["full_dressed_doublet_gap"],
                    "dispersive_holdout_port":dispersive(P["holdout"],inferred)})
    path=HERE/"results.json"
    if options.check:
        old=json.loads(path.read_text(encoding="utf-8"))
        def equal(a,b):
            if isinstance(a,dict):
                return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
            return np.allclose(a,b,rtol=3e-8,atol=1e-9)
        assert equal(result,old)
        print("3226 full two-way quantum conversion and dispersive shifts OK")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
