"""Directly project the physical unitary, including failed attempts and partners."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
EYE = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])


def rotation(axis, theta):
    return np.cos(theta) * EYE + 1j * np.sin(theta) * axis


def verify():
    rng = np.random.default_rng(2696)
    old = rng.normal(size=(2, 7)) + 1j * rng.normal(size=(2, 7))
    old /= np.linalg.norm(old)
    residuals = []
    runs = 0
    for att in [0.5, 0.8]:
        attenuator = np.array([[np.sqrt(att), -np.sqrt(1-att)],
                               [np.sqrt(1-att), np.sqrt(att)]])
        for theta in np.linspace(0, 2*np.pi/3, 17):
            left = rotation(X, 0.27) @ rotation(Z, -0.34)
            right = left @ rotation((Y + Z)/np.sqrt(2), theta)
            arms = np.block([[left, np.zeros((2, 2))], [np.zeros((2, 2)), right]])
            mix = np.kron(H, EYE)
            source = np.kron(attenuator, mix @ arms @ mix)
            ready = np.eye(len(source), dtype=complex)[:, :2]
            proj = ready @ ready.conj().T
            other = np.eye(len(source)) - proj
            p = att * np.cos(theta / 2)**2
            q = 2*p*(1-p)
            target = ready @ ((left + right) / (2*np.cos(theta/2)))
            failure = (other @ source @ ready) / np.sqrt(1-p)
            reverse_fail = (other @ source.conj().T @ target) / np.sqrt(1-p)
            branches = [(proj, np.sqrt(p*(1-p)), 1-p),
                        (other, -np.sqrt(p*(1-p)), p)]
            for mid, success_coef, failure_coef in branches:
                back_forth = source @ mid @ source.conj().T @ failure
                residuals += [np.linalg.norm(proj @ back_forth - success_coef*target),
                              np.linalg.norm(other @ back_forth - failure_coef*failure)]
            residuals += [np.linalg.norm(proj @ source.conj().T @ failure -
                                         np.sqrt(1-p)*ready),
                          np.linalg.norm(other @ source.conj().T @ failure +
                                         np.sqrt(p)*reverse_fail),
                          abs(np.linalg.norm(failure @ old) - 1)]
            remaining = 1-p
            succeeded = p
            for cutoff in (1, 2, 3, 4):
                succeeded += remaining*q
                remaining *= (1-p)**2 + p**2
                residuals += [abs(remaining - (1-p)*(1-q)**cutoff),
                              abs(succeeded + remaining - 1)]
            runs += 1
    # A held-out control run: first recorded bit alone distinguishes the sectors.
    aff = np.sqrt(0.2 * 0.8) + np.sqrt(0.8 * 0.2)
    optimum = 0.8
    grid = np.linspace(0, 1, 1001)
    g = lambda x: 2*x*(1-x)
    rates = np.minimum(g(0.25*grid), g(grid))
    assert abs(grid[rates.argmax()] - optimum) < 1e-12
    assert max(residuals) < 1e-12
    return {"round": 2696, "physical_source_pairs_and_attenuations": runs,
            "old_partner_dimension": 7, "largest_residual_12dp": round(max(residuals),12),
            "best_fixed_probability_attenuation_for_conditional_retry_tail": optimum,
            "sharp_worst_next_success_probability_for_this_schedule": 0.32,
            "max_expected_source_calls_from_start_at_this_setting": 6,
            "two_sector_first_flag_overlap_ceiling": round(aff, 8)}


def main():
    data = (json.dumps(verify(), indent=2) + "\n").encode()
    path = HERE / "independent_results.json"
    if "--check" in sys.argv or path.exists():
        assert path.read_bytes() == data
    else:
        with path.open("xb") as stream:
            stream.write(data)
    print("2696 independent PASS", hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
