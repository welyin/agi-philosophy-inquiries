"""Two simultaneous internal probes, with the four spin sectors and all 448 orbitals."""
import argparse
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
PRIOR = runpy.run_path(str(HERE.parent / "3225" / "check.py"))
BRIDGE = PRIOR["BRIDGE"]
SITES = [21, 24, 42]
DISPLACEMENT = 0.002
FLIP = np.array([[0., 1.], [1., 0.]])


def outcomes(energies, modes, h, force_left, force_right, frequency, duration):
    n = len(energies)
    # Probe order is 00, 01, 10, 11. The material zero of energy is its ground energy.
    free = np.kron(np.eye(4), h-energies[0]*np.eye(n))
    free += np.diag(np.repeat([0, frequency, frequency, 2*frequency], n))
    coupling = np.kron(np.kron(FLIP, np.eye(2)), np.diag(-DISPLACEMENT*force_left))
    coupling += np.kron(np.kron(np.eye(2), FLIP), np.diag(-DISPLACEMENT*force_right))
    H = free + coupling
    e, u = np.linalg.eigh(H)
    initial = np.kron(np.eye(4)[:, [0, 2]], modes[:, :1])
    final = u @ (np.exp(-1j*(e-e[0])*duration)[:, None] * (u.T @ initial))
    residual = np.linalg.norm(H @ u - u*e, "fro")
    nonorthogonality = np.linalg.norm(u.T @ u - np.eye(len(e)), "fro")
    assert nonorthogonality + duration*residual*(1+nonorthogonality) < 5e-7
    psi = final.reshape(2, 2, n, 2)
    unconditional = np.linalg.norm(psi[:, 1, :, 1])**2
    returned = abs(modes[:, 0] @ psi[0, 1, :, 1])**2
    env0, env1 = psi[:, 0, :, 0].flatten(), psi[:, 1, :, 1].flatten()
    coherence = np.vdot(env0, env1) * np.exp(1j*frequency*duration)
    entanglement_fidelity = (np.vdot(env0, env0).real + unconditional + 2*coherence.real)/4
    interaction = np.real(np.vdot(final[:, 1], coupling @ final[:, 1]))
    free_energy = np.real(np.vdot(final[:, 1], free @ final[:, 1]))
    assert abs(free_energy + interaction - frequency) < 1e-10
    return {"receiver_excited_unconditioned": unconditional,
            "receiver_excited_sender_and_material_reset": returned,
            "entanglement_fidelity_fixed_phase": entanglement_fidelity,
            "switch_off_work_for_single_input_Jzz": -interaction}


def compute():
    # run_path loads a private set of the old input parameters.
    PRIOR["CFG"]["support_sites"] = SITES
    forces = PRIOR["support_forces"]()
    h, _, _ = BRIDGE["path_operators"](math.pi/4)
    h += np.diag(BRIDGE["diagonals"]("intact_two_dimers"))
    energy, modes = np.linalg.eigh(h)
    elements = (forces * modes[:, 0]) @ modes
    frequency = energy[2]-energy[0]
    duration = math.pi/(math.sqrt(2)*DISPLACEMENT*abs(elements[0, 2]))
    table = {}
    for j in (1, 2):
        left, right = elements[0, 2], elements[j, 2]
        length = math.hypot(left, right)
        resonant = (left*right/length**2*(math.cos(DISPLACEMENT*length*duration)-1))**2
        reads = outcomes(energy, modes, h, forces[0], forces[j], frequency, duration)
        reads["resonant_three_level_forecast"] = resonant
        table[str(SITES[j])] = reads
    mat = h.reshape(64, 7, 64, 7)
    arrow, neutral = mat[:, 0, :, 0], mat[0, :, 0, :]-h[0, 0]*np.eye(7)
    assert np.max(abs(h - np.kron(arrow, np.eye(7)) - np.kron(np.eye(64), neutral))) < 2e-12
    assert np.ptp(forces[0].reshape(64, 7), axis=1).max() == 0
    neutral_e = np.linalg.eigvalsh(neutral)
    assert abs(energy[3]-energy[0]-(neutral_e[1]-neutral_e[0])) < 1e-11
    return {"dimension": 4*len(energy), "duration_hbar_over_Jzz": duration,
            "frequency_Jzz_over_hbar": frequency, "displacement": DISPLACEMENT,
            "force_weights_on_shared_line": (elements[:, 2]**2).tolist(), "receivers": table}


def rounded(obj):
    if isinstance(obj, list):
        return [rounded(x) for x in obj]
    if isinstance(obj, dict):
        return {k: rounded(x) for k, x in obj.items()}
    return float(f"{obj:.6g}") if isinstance(obj, (float, np.floating)) else obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    path = HERE / "independent_results.json"
    result = rounded(compute())
    if parser.parse_args().check:
        assert json.loads(path.read_text(encoding="utf8")) == result
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print("3226 two simultaneous probes, partner and full source verified")
