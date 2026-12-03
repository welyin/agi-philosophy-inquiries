"""Mean energies, equal global spectra, and an independent test of the terminal probe."""
import argparse
import hashlib
import json
from math import pi
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf8"))


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=3e-13)


def rnd(x):
    rounded = round(float(x), 11)
    return rounded if rounded else 0.0


def evolve(matrix, t):
    vals, vecs = np.linalg.eigh(matrix)
    return (vecs*np.exp(-1j*t*vals)) @ vecs.conj().T


def compensated_contacts(strip, thermal):
    cfg = read(Path("../2127")/strip["path_calibration"])
    assert cfg["uniform_hopping_in_units_g"] == [1, 1, 1, 1]
    routes = np.array([[int(i < j) for i in range(4)]
                       + [int(i >= j) for i in range(4)]
                       + [int(i == j) for i in range(5)] for j in range(5)])
    shifts = routes-routes[0]
    contacts = []
    for i in range(4):
        mask = [i, 4+i, 8+i, 9+i]
        start, end = shifts[i, mask], shifts[i+1, mask]
        t = np.zeros((5, 5))
        for j, row in enumerate(shifts):
            phrase = row[mask]
            if np.array_equal(phrase, start):
                other = row.copy()
                other[mask] = end
                k = np.flatnonzero(np.all(other == shifts, axis=1)).item()
                t[j, k] = t[k, j] = 1
        assert t.sum() == 2 and t[i, i+1] == 1
        contacts.append(t)
    cap = thermal["finite_edge_limit"]
    bank = 2*cap-1
    for m in range(-cap+1, cap):
        levels = m+shifts
        stores = bank+m*m-levels**2
        assert np.max(abs(levels)) <= cap and np.min(stores) >= 0 and np.max(stores) <= 2*bank
        assert np.all(levels**2+stores == bank+m*m)
    return contacts


def witness(state, t, contacts):
    tight = sum(contacts)
    last = contacts[-1]
    evolved = evolve(tight, t) @ state
    pop = abs(evolved)**2
    for coupling in contacts:
        close(np.vdot(evolved, coupling @ evolved), 0)
    weight = np.vdot(evolved, last @ last @ evolved).real
    close(weight, pop[3]+pop[4])
    for phi in (0, .17, pi/2, pi):
        phase = np.vdot(evolved, evolve(last, phi) @ evolved)
        close(phase, 1+weight*(np.cos(phi)-1))
        # A phase coupled only to the occupied subspace with a hidden fair sign.
        fake = sum(np.vdot(evolved, evolve(last@last, s*phi) @ evolved)
                   for s in (1, -1))/2
        close(phase, fake)
    close(evolve(last, 2*pi), np.eye(5))
    forced = abs(evolve(last, pi/2) @ evolved)**2
    close(forced[4], pop[3])
    for s in (1, -1):
        close(abs(evolve(last@last, s*pi/2) @ evolved)**2, pop)
    return {"path_population":[rnd(p) for p in pop],
            "terminal_variance_over_g_squared":rnd(weight),
            "pi_pointer_flip":rnd(weight),
            "forced_quarter_pulse_click_real":rnd(forced[4]),
            "forced_quarter_pulse_click_hidden_fair_diagonal":rnd(pop[4])}


def calculate():
    contract = read("inputs.json")
    strip = read(contract["strip_contract"])
    old = read(contract["strip_result"])
    contacts = compensated_contacts(strip, read(contract["thermal_contract"]))
    tight = sum(contacts)
    assert contract["right_contact_index_zero_based"] == len(contacts)-1
    assert contract["read_duration_gt_over_hbar"] == "2pi"
    assert contract["old_source_clock_gt_over_hbar"] == "pi"
    assert contract["pointer_phases_over_pi"] == [.5, 1]
    s = np.diag([1, -1, 1, -1, 1])
    for c in contacts:
        close(s @ c @ s, -c)
    e0, e1 = np.eye(5)[:2]
    vminus, vplus = [(e0+z*1j*e1)/np.sqrt(2) for z in (-1, 1)]
    close(evolve(contacts[0], pi/4) @ e0, vminus)
    close(evolve(contacts[0], 3*pi/4) @ e0, -vplus)
    for v in (e0, e1, vminus, vplus):
        close(abs(np.vdot(v, s @ v.conj())), 1)
    # Every whole-chain energy projector gives the same weight in these preparations.
    spectrum, modes = np.linalg.eigh(tight)
    spectral = abs(modes.T @ vminus)**2
    close(spectral, abs(modes.T @ vplus)**2)
    for c in contacts:
        for proj in ((c@c+c)/2, (c@c-c)/2, np.eye(5)-c@c):
            close(np.vdot(vminus, proj @ vminus), np.vdot(vplus, proj @ vplus))
    # Independent Green function from the five-site path's sine eigenmodes.
    j = np.arange(1, 6)
    waves = np.sin(np.outer(j, j)*pi/6)/np.sqrt(3)
    for t in (pi, contract["strong_source_clock_gt_over_hbar"]):
        close(evolve(tight, t), (waves*np.exp(-2j*t*np.cos(j*pi/6))) @ waves.T)
    timing = contract["strong_source_clock_gt_over_hbar"]
    original = [witness(v, pi, contacts) for v in (e0, e1)]
    strong = [witness(v, timing, contacts) for v in (vminus, vplus)]
    close([row["path_population"][-1] for row in original], old["read_one_source_0_or_1"])
    gap = strong[0]["pi_pointer_flip"]-strong[1]["pi_pointer_flip"]
    fail = old["finite_field_strip_headroom_failure_upper_outward"]
    er = contract["finite_error_example"]
    one_error = (er["accepted_state_half_trace_after_preparation"]
                 + timing*er["whole_chain_operator_error_over_g_during_propagation"]
                 + er["combined_freeze_read_control_and_meter_probability_error"])
    full_success_lb = (1-fail)*((1+gap)/2-one_error)
    assert full_success_lb > .7847
    return {"original_at_pi":original, "opposite_local_currents_at_two":strong,
            "common_total_contact_spectrum_over_g":[rnd(x) for x in spectrum],
            "common_initial_total_energy_weights":[rnd(x) for x in spectral],
            "opposite_currents_pointer_gap":rnd(gap), "equal_prior_pointer_success":rnd((1+gap)/2),
            "assumed_per_source_probability_error":rnd(one_error),
            "including_original_guard_failures_equal_prior_success_lower":.7847}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    raw = json.dumps(calculate(), indent=2, sort_keys=True)+"\n"
    path = HERE/"results.json"
    if checking:
        if raw != path.read_text(encoding="utf8"):
            raise SystemExit("2128 result mismatch")
    else:
        path.write_text(raw, encoding="utf8")
    print(hashlib.sha256(raw.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
