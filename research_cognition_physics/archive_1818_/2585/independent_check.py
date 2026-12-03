"""Direct product of four positive seam exposures; basis M,N,a,b."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def index(m, n, a, b):
    return 8*m + 4*n + 2*a + b


def cycle(theta):
    joint = np.zeros((16, 16), complex)
    work_bound = 0
    for m, n, a, b in np.ndindex(2, 2, 2, 2):
        old_a, old_b = a, b
        phase = 1.0 + 0j
        work_variation = 0
        for toggle in ("a", "b", "a", "b"):
            old_parity = a ^ b
            phase *= np.exp(-2j * theta * old_parity)
            if toggle == "a" and m == 0:
                a ^= 1
            if toggle == "b" and n == 0:
                b ^= 1
            work_variation += abs((a ^ b) - old_parity)
        assert (a, b) == (old_a, old_b)
        work_bound = max(work_bound, work_variation)
        joint[index(m,n,a,b), index(m,n,old_a,old_b)] = phase
    return joint, work_bound


def with_local_work(extra_stiffness):
    """Each local 5-level storage starts at level 2. hbar=epsilon=1."""
    diag = []
    peak = 0
    for m, n, a, b in np.ndindex(2, 2, 2, 2):
        initial = (a, b)
        w = {"a": 2, "b": 2}
        phase = 1 + 0j
        for sequence, dwell in ((("a","b","a","b"), math.pi/2),
                                (("b","a","b","a"), math.pi)):
            for station in sequence:
                r = a ^ b
                energy = r + w["a"] + w["b"]
                assert energy == (initial[0] ^ initial[1]) + 4
                phase *= np.exp(-1j * dwell * (energy + extra_stiffness * r))
                if station == "a" and m == 0:
                    a ^= 1
                if station == "b" and n == 0:
                    b ^= 1
                w[station] -= ((a ^ b) - r)
                peak = max(peak, abs(w[station]-2))
            if sequence[0] == "a":
                shift = (2*(1-2*(initial[0]^initial[1])) if m==n==0 else 0)
                assert w == {"a": 2-shift, "b": 2+shift}
        assert initial == (a, b) and w == {"a": 2, "b": 2}
        diag.append(phase)
    return np.diag(diag), peak


def run():
    theta = math.pi/4
    joint, work = cycle(theta)
    target = np.kron(np.diag([1, 1, 1, -1]), np.eye(4))
    assert np.max(abs(joint + target)) < 1e-14
    assert work == 4
    static, peak = with_local_work(0)
    driven, _ = with_local_work(1)
    assert np.allclose(static, np.eye(16))
    assert np.allclose(driven, -target)
    assert peak == 2
    h = np.array([[1, 1], [1, -1]])/math.sqrt(2)
    h_m = np.kron(h, np.eye(8))
    h_n = np.kron(np.eye(2), np.kron(h, np.eye(4)))
    transfer = (h_m @ joint @ h_m) @ (h_n @ joint @ h_n)
    for m, a, b in np.ndindex(2, 2, 2):
        assert np.allclose(transfer[:,index(m,0,a,b)], np.eye(16)[:,index(0,m,a,b)], atol=1e-14)
    disconnected, _ = cycle(0)
    assert np.allclose(disconnected, np.eye(16))

    delta = 0.025
    perturbed, _ = cycle(theta + delta)
    minus = np.array([1.,-1.])/math.sqrt(2)
    plus = np.array([1.,1.])/math.sqrt(2)
    block = perturbed[8:,8:].reshape(2,4,2,4)
    correct = np.einsum("u,uavb,v->ab", minus, block, plus)
    wrong = np.einsum("u,uavb,v->ab", plus, block, plus)
    p = math.cos(2*delta)**2
    assert np.allclose(correct.conj().T @ correct, p * np.eye(4))
    assert np.allclose(wrong.conj().T @ wrong, (1-p) * np.eye(4))
    f = (abs(np.trace(correct)/4)**2 + abs(np.trace(wrong)/4)**2)
    assert abs(f - (1 + math.cos(4*delta)**2)/2) < 1e-12
    return {
        "round": 2585, "status": "conditional discrete-time seam model, not a measurement",
        "dwells_for_controlled_phase": 4, "dwells_for_qubit_transfer": 8,
        "ideal_late_bit_correct_probability": 1, "disconnected_correct_probability": 0.5,
        "returned_old_subspace_dimension_ab": 4,
        "local_work_levels_each_initial_2": 5, "local_peak_shift": peak,
        "paid_relative_stiffness_in_epsilon": 1,
        "locally_settled_cz_dwells": 8,
        "static_only_cz_without_relative_exposure": False,
        "max_basis_absolute_work_variation_per_cycle_in_epsilon": work,
        "common_theta_error_radians": delta, "m1_correct_probability": round(p,12),
        "equal_prior_correct_probability": round((1+p)/2,12),
        "m1_worst_uncorrected_old_entanglement_fidelity": round(f,12),
        "permanent_a_tag_old_bell_fidelity_ceiling": 0.5,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    data = (json.dumps(run(), indent=2) + "\n").encode()
    out = Path(__file__).with_name("independent_results.json")
    if parser.parse_args().check:
        if out.read_bytes() != data:
            raise SystemExit("independent 2585 mismatch")
    else:
        out.write_bytes(data)
    print("2585 independent", hashlib.sha256(data).hexdigest()[:12])
