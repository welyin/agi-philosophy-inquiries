"""Compare a finite relative-phase instrument and full reaction charges on old trials."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def run():
    here = Path(__file__).resolve().parent
    config = json.loads((here / "inputs.json").read_text(encoding="utf-8"))
    old = json.loads((here / config["previous"]).read_text(encoding="utf-8"))
    c, gap, hbar, phi = (config[k] for k in ("speed", "rest_gap", "hbar", "initial_relative_phase"))
    direction = np.subtract(*reversed(old["pre_registered_ports"]))
    direction /= np.linalg.norm(direction)
    shift = np.array(config["lab_translation"])
    hadamard = np.eye(4, dtype=complex)
    hadamard[1:3, 1:3] = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    state = np.array([0, 1, np.exp(1j*phi), 0]) / np.sqrt(2)
    rows = []
    for trial in old["trials"]:
        energy = trial["cargo_energy_after"]
        pc = trial["momentum_after"] * c
        rest = math.sqrt(energy**2 - pc**2)
        beta = pc/energy
        time = old["distance"] / (beta*c)
        proper_time = time * rest/energy
        assert abs(2*proper_time - trial["phase_advance"]) < 1e-9
        accessory_rest = config["accessory_one_excitation_rest_energy"]
        rest_spectrum = rest + accessory_rest + gap*np.array([-1, 0, 0, 1])
        gamma = energy/rest
        phase_generator = gamma*rest_spectrum*(shift[0] - beta/c*np.dot(shift[1:], direction))
        translation = np.diag(np.exp(-1j*phase_generator/hbar))
        assert np.linalg.norm(translation @ hadamard - hadamard @ translation) < 1e-12
        # Incorrect unbacked contact mixes |00> with |01>; mechanical ports alone
        # supply no compensation for the extra excitation charge.
        unpaid = np.eye(4, dtype=complex)
        unpaid[:2, :2] = hadamard[1:3, 1:3]
        comm_error = np.linalg.norm(translation @ unpaid - unpaid @ translation)
        assert comm_error > 0.1
        propagated = np.exp(-1j*rest_spectrum*proper_time/hbar)*state
        pass_probability = abs((hadamard @ propagated)[1])**2
        wrong = propagated.copy()
        wrong[1] *= np.exp(-1j*gap*(time-proper_time)/hbar)
        wrong_probability = abs((hadamard @ wrong)[1])**2
        assert abs(pass_probability-0.75) < 1e-12
        assert abs(wrong_probability-pass_probability) > 0.05
        rows.append({
            "trial": trial["trial"],
            "old_energy": energy,
            "separate_accessory_energy": round(float(gamma*accessory_rest), 10),
            "separate_accessory_momentum_along_cargo": round(float(gamma*accessory_rest*beta/c), 10),
            "proper_time": round(float(proper_time), 10),
            "calibrated_output": round(float(pass_probability), 10),
            "wrong_single_lab_clock_output": round(float(wrong_probability), 10),
            "unpaid_gate_translation_commutator_norm": round(float(comm_error), 10),
        })
    return {"round": 2783, "trials": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    target = Path(__file__).with_name("results.json")
    if args.write:
        target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.check and json.loads(target.read_text(encoding="utf-8")) != result:
        raise SystemExit("saved conditional matter table differs")
    print(json.dumps(result, indent=2))
