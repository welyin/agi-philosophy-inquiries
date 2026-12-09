"""Exact labelled-rail transfer and an eight-setting independent output analyzer."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
POS = tuple(itertools.product((0, 1), repeat=3))
COLORS = tuple(itertools.product(range(3), repeat=3))
I3 = np.eye(3)


def tensor(matrices):
    ans = np.array([[1.0]])
    for matrix in matrices:
        ans = np.kron(ans, matrix)
    return ans


def volume_state():
    eps = np.zeros(27)
    for perm in itertools.permutations(range(3)):
        inversions = sum(a > b for a, b in itertools.combinations(perm, 2))
        eps[COLORS.index(perm)] = (-1) ** inversions / np.sqrt(6)
    return eps


def real_imag(z):
    return [float(z.real), float(z.imag)]


def hamiltonian(t, u, triple_shift=0.0, n=3):
    bits = tuple(itertools.product((0, 1), repeat=n))
    hopping = np.zeros((len(bits), len(bits)))
    energy = np.zeros(len(bits))
    for i, row in enumerate(bits):
        k = sum(row)
        energy[i] = u*k*(n-k)
        if n == 3 and k in (0, 3):
            energy[i] += triple_shift
        for j in range(n):
            other = list(row)
            other[j] = 1 - row[j]
            hopping[bits.index(tuple(other)), i] = -t
    return hopping, np.diag(energy)


def evolve(ham, time):
    values, vecs = np.linalg.eigh(ham)
    return vecs @ (np.exp(-1j*values*time) * vecs[0].conj())


def closed_form(t, u, shift=0.0):
    center = np.array([2*u-2*t, 2*u+2*t]) - shift
    root = np.hypot(center, np.sqrt(12)*t)
    low = shift - 6*t*t/(center+root)
    high = shift + (center+root)/2
    weights = (1 - center/root)/2
    return low, high, weights


def color_output(pos_amp, transfers):
    eps = volume_state()
    return np.array([amp*tensor([w if x else I3 for x, w in zip(pos, transfers)]) @ eps
                     for amp, pos in zip(pos_amp, POS)])


def analyzer(state, n_angles):
    # Three actual equatorial readouts using identity color references.
    angles = 2*np.pi*np.arange(n_angles)/n_angles
    values = []
    for phi in angles:
        mean = sum(np.exp(1j*(3-2*sum(pos))*phi) * np.vdot(state[7-j], state[j])
                   for j, pos in enumerate(POS))
        assert abs(mean.imag) < 1e-12 and abs(mean.real) <= 1+1e-12
        values.append(float(mean.real))
    return values, np.mean(np.array(values)*np.exp(-3j*angles))


def at_times(t, u, cfg):
    hopping, pair = hamiltonian(t, u)
    low, high, wh = closed_form(t, u)
    gap = float(low[1] - low[0])
    time = np.pi/gap
    w = np.diag(np.exp(1j*np.pi*np.array(cfg["common_transport_phases_in_pi"])))
    windows = {}
    for mark, target_time in [("full", time), ("half", time/2)]:
        state = evolve(hopping+pair, target_time)
        g = (1-wh)*np.exp(-1j*low*target_time)+wh*np.exp(-1j*high*target_time)
        assert np.allclose([state[0], state[-1]], [np.mean(g), (g[0]-g[1])/2], atol=2e-11)
        spectra = {}
        for label, ws in (("identity", [I3]*3), ("registered_W", [w]*3)):
            raw, coef = analyzer(color_output(state, ws), cfg["equatorial_settings"])
            expected = np.conj(state[-1])*state[0]*np.linalg.det(ws[0]).conjugate()
            assert abs(coef-expected) < 2e-12
            spectra[label] = {"raw_three_bit_products": raw, "third_harmonic": real_imag(coef)}
        windows[mark] = {"time": target_time, "left_probability": float(abs(state[0])**2),
                         "right_probability": float(abs(state[-1])**2),
                         "split_probability": float(np.sum(abs(state[1:-1])**2)),
                         "analyzers": spectra}
    err = cfg["error_contract"]
    generator_error = (3*err["absolute_hopping_error_including_link_registration_per_rail"]
                       + 2*err["absolute_common_pair_cost_error"]+err["loaded_generator_residual_norm"])
    time_error = err["absolute_gate_time_error"]*(2*u+3*t+generator_error)
    state_trace_bound = (time*generator_error + time_error + err["digital_unitary_error_if_used"]
                         + err["preparation_readout_half_trace_distance_sum"])
    # Strang global bound, A=hopping on both sides; arbitrary real time.
    comm = hopping @ pair - pair @ hopping
    coeff = (np.linalg.norm(hopping @ comm-comm @ hopping, 2)
             + 2*np.linalg.norm(pair @ comm-comm @ pair, 2))/24
    steps = math.ceil(math.sqrt(time**3*coeff/err["digital_unitary_error_if_used"]))
    return {"low_eigenvalues": low.tolist(), "doublet_gap": gap, "leading_gap": 3*t**3/u**2,
            "high_weight_per_parity": wh.tolist(), "anytime_split_ceiling": float(2*sum(wh*(1-wh))),
            "full_transfer_floor": float((1-sum(wh))**2), "windows": windows,
            "max_trace_distance_with_clock_and_readout": state_trace_bound,
            "eight_phase_complex_coefficient_error_before_sampling": 2*state_trace_bound,
            "optional_strang_steps_to_full_window": steps}


def run(cfg):
    t = cfg["hopping"]
    costs = cfg["pair_separation_costs"]
    sites = {str(int(u)): at_times(t, u, cfg) for u in costs}
    shift = cfg["endpoint_triple_shift_rival"]
    u = costs[0]
    for n in (1, 2):
        h0 = sum(hamiltonian(t, u, n=n))
        assert np.array_equal(h0, sum(hamiltonian(t, u, shift, n)))
    shifted_lows = closed_form(t, u, shift)[0]
    old_time = sites[str(int(u))]["windows"]["full"]["time"]
    rival = evolve(sum(hamiltonian(t, u, shift)), old_time)
    # Determinants of the individual operations are one, yet overlap vanishes.
    cycle = np.roll(I3, shift=1, axis=0)
    eps = volume_state()
    overlap = np.vdot(eps, tensor((I3, I3, cycle)) @ eps)
    assert abs(overlap) < 1e-12 and np.isclose(np.linalg.det(cycle), 1.)
    err = cfg["error_contract"]
    shots = math.ceil(2*math.log(2*cfg["equatorial_settings"]/err["eight_setting_failure_probability"])
                      /err["shot_mean_halfwidth"]**2)
    return {"pair_costs": sites, "rival": {"triple_endpoint_shift": shift,
            "doublet_gap": float(shifted_lows[1]-shifted_lows[0]),
            "right_at_unshifted_full_time": float(abs(rival[-1])**2)},
            "different_registered_links": {"determinants": [1, 1, 1], "volume_recovery": abs(overlap)**2},
            "shots_per_phase_and_transport_for_eight_simultaneous_bounds": shots}


def check_tree(current, saved):
    if isinstance(current, dict):
        assert current.keys() == saved.keys()
        for key in current:
            check_tree(current[key], saved[key])
    else:
        np.testing.assert_allclose(current, saved, rtol=1e-10, atol=2e-10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = run(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    path = HERE/"results.json"
    if args.write:
        with path.open("x", encoding="utf-8") as out:
            json.dump(data, out, ensure_ascii=False, indent=2, allow_nan=False)
            out.write("\n")
    else:
        check_tree(data, json.loads(path.read_text(encoding="utf-8")))
        print("2992: labelled transport, phase readout and occupancy tests passed")
