"""Audit a single-column source, a differential clock, and transfer of an unknown parent."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def sorted_role():
    old = HERE.parent / "1918"
    spec = importlib.util.spec_from_file_location("paid_role_sort", old / "check.py")
    data = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(data)
    seed = json.loads((old / "inputs.json").read_text(encoding="utf8"))["seed"]
    fixed = data.actual_sort(seed)
    assert np.allclose(fixed[:2], 0) and np.allclose(fixed[4:], 0)
    return np.diag([1, -1]) @ fixed[2:4]  # Calibrated, neutral sorting sign.


def source_blocks(config):
    d = config["bank_support"]
    amps = np.asarray(config["relative_source_amplitudes"])
    amps = amps / np.linalg.norm(amps)
    ep = config["neutral_excitation_energy"]
    ea, eb = config["energies"]
    unit = config["bank_quantum"]
    # Basis is species P,A,B times the same finite bank including its overflow buffer.
    positions = np.arange(3*(d+1)).reshape(3, d+1)
    h = np.repeat([ep, ea, eb], d+1) + np.tile(unit*np.arange(d+1), 3)
    source = np.eye(3*(d+1))
    for n in range(d):
        p, a, b = positions[0, n], positions[1, n+1], positions[2, n]
        bright = np.array([0.0, *amps])
        parent = np.array([1.0, 0.0, 0.0])
        # A reflection exchanging the parent with the bright vector.
        block = np.eye(3) - np.outer(parent-bright, parent-bright)
        source[np.ix_([p,a,b],[p,a,b])] = block
        assert np.allclose(source[[a,b],p], amps)
    assert np.allclose(source @ source, np.eye(len(h)))
    assert np.allclose((h[:,None]-h[None,:])*source, 0)
    return amps


def protocol(config, time, bank_time, supply):
    base = sorted_role()
    assert np.allclose(base, np.eye(2))
    amps = source_blocks(config)
    d = config["bank_support"]
    hadamard = np.array([[1, 1], [1, -1]])/math.sqrt(2)
    steps = np.array([1, 0])
    attenuation = min(abs(amps))/amps
    # Output: physical pair type, compensated bank, returned path bit.
    success = np.zeros((2, d+1, 2, 2), complex)
    for s in range(2):
        for j, ej in enumerate(config["energies"]):
            for n, incoming in enumerate(supply):
                m = n + steps[j]
                action = ej*time + config["bank_quantum"]*m*bank_time
                tag = hadamard @ np.diag([1, np.exp(-1j*action)]) @ hadamard
                # Comparing the original role to the neutral tag clears the role on success.
                picked = tag[s, 0] * attenuation[s] * np.eye(2)[:,s]
                success[j,m,:,s] += incoming*base[s,s]*amps[j]*(tag.conj().T @ picked)
    return success


def calculate():
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    d = cfg["bank_support"]
    n = np.arange(d)
    supply = math.sqrt(2/(d+1))*np.sin((n+1)*math.pi/(d+1))
    delay = math.pi / (cfg["energies"][1]-cfg["energies"][0])
    good = protocol(cfg, delay, 0.0, supply)
    matrix = good.reshape(-1, 2)
    assert np.allclose(matrix.conj().T @ matrix, .2*np.eye(2))
    assert np.allclose(good[:,:,1,:], 0) and np.allclose(good[0,:,:,1], 0)
    assert np.allclose(good[1,:,:,0], 0)
    vis = np.vdot(good[0,:,0,0], good[1,:,0,1]).real/.2
    assert np.isclose(vis, math.cos(math.pi/(d+1)))
    sharp = np.eye(d)[:,0]
    blind = protocol(cfg, delay, delay, sharp).reshape(-1,2)
    assert np.linalg.matrix_rank(blind, tol=1e-9) == 1
    offset = cfg["example_timing_offset"]
    drifted = protocol(cfg, delay+offset, 0.0, supply).reshape(-1,2)
    singular = np.linalg.svd(drifted, compute_uv=False)
    eta = max(abs(np.exp(-1j*np.array(cfg["energies"])*offset)-1))
    deviation = np.linalg.norm(drifted-matrix, ord=2)
    assert deviation <= 2*eta and min(singular) >= math.sqrt(.2)-2*eta
    return {"success_probability_every_unknown_input": .2, "matter_visibility_when_bank_is_unread": round(vis,10),
            "matter_only_entangled_partner_fidelity": round((1+vis)/2,10),
            "sharp_bank_matter_only_partner_fidelity": .5,
            "comoving_compensator_selected_output_map_rank_at_n0": 1,
            "example_timing_drift_actual_isometry_error": round(float(deviation),10),
            "timing_drift_two_query_upper_bound": round(float(2*eta),10),
            "timing_drift_success_extremes": np.round(sorted(singular**2),10).tolist()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    output = json.dumps(result, indent=2) + "\n"
    target = HERE / "results.json"
    if args.check:
        assert json.loads(target.read_text(encoding="utf8")) == result
    else:
        target.write_text(output, encoding="utf8")
    print("1929 main", hashlib.sha256(output.encode()).hexdigest()[:12])
