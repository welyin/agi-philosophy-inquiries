"""Partner test at the trap and again after the same static contact releases it."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def compute():
    sites, trap, root, port = 64, 64, 0, 1
    rung_over_leg = 12.9 / 3.6
    address = np.zeros((sites + 1, sites + 1))
    for j in range(sites):
        address[j, (j + 1) % sites] = address[(j + 1) % sites, j] = 0.5
    address[trap, port] = address[port, trap] = 1
    eigenvalues, eigenvectors = np.linalg.eigh(address)
    propagator = (eigenvectors * np.exp(-1j * eigenvalues)) @ eigenvectors.T
    leg_phases = np.exp(-1j * np.array([1, -1]) * rung_over_leg / 2)

    # Logical systems use the X eigenbasis, with an independently held partner.
    # Full amplitudes are address, leg, old partner, local tag, remote copy.
    def local_registration(state):
        out = state.copy()
        out[trap, 1] = out[trap, 1][:, ::-1, :]
        return out

    def evolve(state):
        before = local_registration(state)
        bulk = np.tensordot(propagator, before, axes=(1, 0))
        bulk *= leg_phases[None, :, None, None, None]
        return local_registration(bulk)

    def select(state, site):
        out = np.zeros_like(state)
        out[site] = state[site]
        probability = np.linalg.norm(out)**2
        return out / math.sqrt(probability), probability

    def old_pair_fidelity(state, site, duration):
        corrected = state[site] * np.conj(leg_phases[:, None, None, None]) ** duration
        contracted = (corrected[0, 0] + corrected[1, 1]) / math.sqrt(2)
        return float(np.linalg.norm(contracted)**2)

    initial = np.zeros((sites + 1, 2, 2, 2, 2), complex)
    initial[root, 0, 0, 0, 0] = initial[root, 1, 1, 0, 0] = 1 / math.sqrt(2)
    load, p_first = select(evolve(initial), trap)
    assert abs(p_first - abs(propagator[trap, root])**2) < 1e-12
    assert abs(old_pair_fidelity(load, trap, 1) - 0.5) < 1e-12
    rows = []
    for overlap in (1, 0.6, 0):
        # Extend the controlled preparation to a unitary on the copy's two rails;
        # only the initial blank column is populated.
        written = load.copy()
        written[:, :, :, 1, 0] = overlap * load[:, :, :, 1, 0]
        written[:, :, :, 1, 1] = math.sqrt(1 - overlap**2) * load[:, :, :, 1, 0]
        back, p_second = select(evolve(written), root)
        f = old_pair_fidelity(back, root, 2)
        assert abs(p_second - p_first) < 1e-12
        assert abs(f - (1 + overlap) / 2) < 1e-12
        assert np.linalg.norm(back[:, :, :, 1, :]) < 1e-10
        rows.append({"copy_overlap": overlap, "receiver_optimal_binary_label_success":
                     round((1 + math.sqrt(1 - overlap**2)) / 2, 10),
                     "returned_partner_Bell_conditional": round(f, 10),
                     "old_pair_Bell_and_both_address_flags_per_start": round(p_first * p_second * f, 10)})
    return {"round": 2448, "N": sites, "root": root, "port": port, "stride": 1,
            "Jr_over_Jl": round(rung_over_leg, 9), "g_over_Jl": 1, "dimensionless_dwell_each": 1,
            "first_trap_probability": round(float(p_first), 10),
            "conditional_root_return_probability": round(float(p_second), 10),
            "flags_both_per_start": round(float(p_first * p_second), 10),
            "partner_Bell_at_trap_with_local_tag_unread": 0.5, "test_rows": rows,
            "return_Bell_ceiling_at_95percent_remote_which_label_success":
            round(0.5 + math.sqrt(0.95 * 0.05), 10)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    result = (json.dumps(compute(), indent=2, allow_nan=False) + "\n").encode()
    path = Path(__file__).with_name("independent_results.json")
    if check or path.exists():
        assert result == path.read_bytes()
    else:
        with path.open("xb") as stream:
            stream.write(result)
    print("2448 independent", hashlib.sha256(result).hexdigest()[:12])
