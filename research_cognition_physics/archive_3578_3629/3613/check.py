"""Finite reversible courier. Run without arguments to write, --check to verify."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
I = json.loads((BASE / "inputs.json").read_text(encoding="utf-8"))
N, OMEGA = I["edges"], I["omega"]
T = math.pi / OMEGA
EDGES = np.arange(1, N + 1)
G = (OMEGA / 2) * np.sqrt(EDGES * (N + 1 - EDGES))
CLOCK = np.diag(G, 1) + np.diag(G, -1)


def cursor(t):
    x = OMEGA * t / 2
    return np.array([(-1j)**n * math.sqrt(math.comb(N, n)) *
                     math.cos(x)**(N - n) * math.sin(x)**n for n in range(N + 1)])


def ready(t, edge):
    return float(np.sum(abs(cursor(t)[edge:])**2))


def crossing(edge, probability):
    left, right = 0.0, T
    for _ in range(60):
        mid = (left + right) / 2
        if ready(mid, edge) < probability:
            left = mid
        else:
            right = mid
    return (left + right) / 2


def make_maps(refresh, intervention):
    # Words have S, mask1, mask2, record A, record B, reference R, ready A/B.
    x = np.arange(256)
    targets = np.tile(x, (N, 1))
    targets[I["mask_edge"] - 1] ^= (x >> 1) & 1
    targets[I["first_record_edge"] - 1] ^= ((x & 1) << 3) | 64
    targets[I["choice_edge"] - 1] ^= intervention
    if refresh:
        targets[I["refresh_edge"] - 1] ^= ((x >> 1) ^ (x >> 2)) & 1
    targets[I["second_record_edge"] - 1] ^= ((x & 1) << 4) | 128
    return targets


def input_register():
    a = (np.array(I["reference_amplitudes_real"]) +
         1j * np.array(I["reference_amplitudes_imag"]))
    a = a.reshape((2, 2)) / np.linalg.norm(a)  # rows R, columns S
    psi = np.zeros(256, complex)
    for r, s, mask1, mask2 in np.ndindex(2, 2, 2, 2):
        psi[s + 2*mask1 + 4*mask2 + 32*r] = a[r, s] / 2
    return psi, a @ a.conj().T


def propagate_local(psi, targets, time):
    # Full 8192-component state. Apply only neighboring blocks; Taylor step
    # size obeys ||delta H|| < .8 and degree 16 bounds accumulation below 2e-13.
    left = np.arange(N)[:, None]
    def hamiltonian(state):
        new = np.zeros_like(state)
        new[1:] = G[:, None] * state[left, targets]  # U is involutive here
        new[:-1] += G[:, None] * state[left + 1, targets]
        return new

    state = np.zeros((N + 1, len(psi)), complex)
    state[0] = psi
    steps = max(1, math.ceil(time * N * OMEGA / 1.5))
    for _ in range(steps):
        term, updated = state, state.copy()
        for degree in range(1, 17):
            term = (-1j * time / (steps * degree)) * hamiltonian(term)
            updated += term
        state = updated
    return state


def record_blocks(state):
    blocks = np.zeros((2, 2, 2, 2), complex)
    for a, b, s, x, y in np.ndindex(2, 2, 2, 2, 2):
        index = 192 + s + 2*x + 4*y + 8*a + 16*b
        amp = state[[index, index + 32]]
        blocks[a, b] += np.outer(amp, amp.conj())
    return blocks


def monitoring(t, groups):
    amplitudes = cursor(t)
    energies, modes = np.linalg.eigh(CLOCK)
    to_endpoint = (modes[-1] * np.exp(-1j * energies * (T - t))) @ modes.T
    out_probability = second_moment = mean_energy = 0.
    for mask in groups:
        component = amplitudes * mask
        out_probability += abs(to_endpoint @ component)**2
        h_component = CLOCK @ component
        second_moment += np.vdot(h_component, h_component).real
        mean_energy += np.vdot(component, h_component).real
    return {"delivery": float(out_probability), "mean_energy": float(mean_energy),
            "energy_second_moment": float(second_moment)}


def compute():
    first, second = I["first_record_edge"], I["second_record_edge"]
    psi, rho_r = input_register()
    clock_e = np.linalg.eigvalsh(CLOCK)
    assert np.allclose(clock_e, OMEGA * (np.arange(N + 1) - N/2), atol=2e-13)
    records, max_error = [], 0.
    for refreshed, u in np.ndindex(2, 2):
        perm = make_maps(refreshed, u)
        output = propagate_local(psi, perm, T)
        blocks = record_blocks(output[-1])
        weights = np.trace(blocks, axis1=2, axis2=3).real
        for a, b in np.ndindex(2, 2):
            weight = .25 if refreshed else .5 * int(b == (a ^ u))
            max_error = max(max_error, float(np.max(abs(blocks[a, b] - weight*rho_r))))
        records.append({"fresh": bool(refreshed), "middle_flip": u,
                        "P_ab": weights.tolist(), "delivery": float(np.linalg.norm(output[-1])**2)})
    assert max_error < 2e-12
    mid = T / 2
    middle_state = propagate_local(psi, make_maps(True, 1), mid)
    middle_marginal = np.sum(abs(middle_state)**2, axis=1)
    assert np.max(abs(middle_marginal - abs(cursor(mid))**2)) < 2e-12
    first_median = crossing(first, .5)
    n = np.arange(N + 1)
    cut = [n < first, n >= first]
    audits = {"first_flag_at_its_median": monitoring(first_median, cut),
              "first_flag_at_midpoint": monitoring(mid, cut),
              "complete_position_at_midpoint": monitoring(mid, [n == j for j in n]),
              "no_copy": monitoring(mid, [n >= 0])}
    for t, label in [(first_median, "first_flag_at_its_median"), (mid, "first_flag_at_midpoint")]:
        p = ready(t, first)
        assert abs(audits[label]["delivery"] - (p*p + (1-p)**2)) < 2e-12
    assert abs(audits["complete_position_at_midpoint"]["delivery"] -
               math.comb(2*N, N) / 4**N) < 2e-12
    second_basis = []
    for angle in I["pointer_angles"]:
        # First pointer records in Z with adjustable overlap; project S onto +X.
        joint = np.array([[1., 0.], [math.cos(angle), math.sin(angle)]]) / math.sqrt(2)
        p = float(np.sum(abs(joint.sum(axis=0) / math.sqrt(2))**2))
        assert abs(p - (1 + math.cos(angle))/2) < 1e-14
        second_basis.append({"angle": angle, "P_later_plus_X": p})
    return {"N_edges": N, "dimension_in_setting_sector_with_reference": 256*(N+1),
            "band_edges": [float(clock_e[0]), float(clock_e[-1])],
            "max_link": float(max(G)), "first_mirror_time": T,
            "ready_quantile_times_10_50_90": {
                label: [crossing(edge, p) for p in I["quantiles"]]
                for label, edge in [("A", first), ("B", second)]},
            "midpoint": {"t": mid, "A_ready": ready(mid, first),
                         "B_ready": ready(mid, second),
                         "only_A_ready": ready(mid, first) - ready(mid, second)},
            "end_records": records, "joined_reference_max_error": max_error,
            "extra_read_at_finite_time": audits, "first_pointer_changes_second_basis": second_basis}


def compare(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(compare(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(compare(x, y) for x, y in zip(a, b))
    return bool(np.isclose(a, b, atol=2e-11, rtol=2e-11))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = compute()
    path = BASE / "results.json"
    if args.check:
        assert compare(data, json.loads(path.read_text(encoding="utf-8")))
        print("3613 OK: local evolution, partner blocks, clocks and monitoring")
    else:
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
