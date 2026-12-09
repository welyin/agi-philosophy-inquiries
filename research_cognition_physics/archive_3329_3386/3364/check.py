"""Two labelled, mobile packets on one rail. Uniform-gradient thrust and exchange clock."""

import json
import math
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent


def reference(config, momentum):
    v = config["packet_hopping"]
    wall = config["separation_energy"]
    onsite = config["coincidence_energy"]
    d = (2 * v * math.cos(momentum / 2)) ** 2
    assert wall > 2 * math.sqrt(d)
    odd = -d / wall

    def secular(energy):
        root = math.sqrt((wall - energy) ** 2 - 4 * d)
        tail = 2 * d / (wall - energy + root)
        return energy + 2 * d / (onsite - energy) + tail

    lo, hi = -4 * v, odd
    assert secular(lo) < 0 <= secular(hi)
    for _ in range(64):
        mid = (lo + hi) / 2
        if secular(mid) < 0:
            lo = mid
        else:
            hi = mid
    even = (lo + hi) / 2
    root = math.sqrt((wall - even) ** 2 - 4 * d)
    tail = 2 * d / (wall - even + root)
    f_e = 1 + 2 * d / (onsite - even) ** 2 + tail / root
    f_d = 2 / (onsite - even) + 1 / root
    return np.array([even, odd]), 2 * v * v * np.array([f_d / f_e, 1 / wall])


def matrices(config, parity):
    size = config["relative_cutoff"]
    r = np.arange(0 if parity == "even" else 1, size + 1)
    diag = np.diag(np.where(r == 0, config["coincidence_energy"],
                            np.where(r == 1, 0, config["separation_energy"])))
    bonds = np.ones(len(r) - 1)
    if parity == "even":
        bonds[0] = math.sqrt(2)
    return diag, np.diag(bonds, 1) + np.diag(bonds, -1)


def pulse(config, parity, steps):
    diag, bonds = matrices(config, parity)
    v = config["packet_hopping"]
    time = config["pulse_time"]
    dt = time / steps
    force = config["center_kick"] / time
    nodes, weights = np.polynomial.hermite.hermgauss(config["gauss_nodes"])
    rows = []
    for node in nodes:
        k0 = math.sqrt(2) * config["packet_sigma_k"] * node

        def band(k):
            return np.linalg.eigh(diag - 2 * v * math.cos(k / 2) * bonds)

        init, vecs = band(k0)
        state = vecs[:, 0].astype(complex)
        shift = 0.
        for j in range(steps):
            k = k0 + force * dt * (j + 0.5)
            eig, vecs = band(k)
            phases = np.exp(-0.5j * dt * eig)
            amplitude = (vecs.T @ state) * phases
            half = vecs @ amplitude
            shift += dt * v * math.sin(k / 2) * np.vdot(half, bonds @ half).real
            state = vecs @ (amplitude * phases)
        end, vecs = band(k0 + force * time)
        probs = abs(vecs.T @ state) ** 2
        work = probs @ end - init[0]
        speed = v * math.sin((k0 + force * time) / 2) * np.vdot(state, bonds @ state).real
        rows.append([shift, work, work - force * shift, probs[1:].sum(), speed])
    return dict(zip(("displacement", "internal_and_band_energy_gain", "work_residual",
                     "excited_relative_probability", "end_velocity"),
                    np.asarray(weights) @ np.array(rows) / math.sqrt(math.pi)))


def evaluate(c):
    zero, curvature = reference(c, 0)
    gap = zero[1] - zero[0]
    rest = gap * curvature[::-1] / (curvature[0] - curvature[1])
    offset = rest[0] - zero[0]
    assert np.isclose(offset, rest[1] - zero[1]) and min(rest) > 0
    candidates = {}
    for k in c["heldout_momenta"]:
        energy, _ = reference(c, k)
        for hel, expected in zip(("even", "odd"), energy):
            diag, bonds = matrices(c, hel)
            spectrum = np.linalg.eigvalsh(diag - 2*c["packet_hopping"]*math.cos(k/2)*bonds)
            assert abs(spectrum[0] - expected) < 2e-12
        invariant = (energy[1] - energy[0]) * (sum(energy) + 2 * offset)
        rest_invariant = gap * sum(rest)
        candidates[str(k)] = {"energies":energy.tolist(),"gap":np.diff(energy).item(),
                              "relative_squared_shell_residual":invariant / rest_invariant - 1}
    centers = [zero, *[np.array(candidates[str(k)]["energies"]) for k in (0.6, 1.2)]]
    accuracy = c["finite_peak_energy_accuracy"]
    def allowed_offset(first, second):
        # The same unknown energy zero is allowed for every momentum.
        num = (first[1]**2-first[0]**2) - (second[1]**2-second[0]**2)
        den = 2*((second[1]-second[0])-(first[1]-first[0]))
        num_error = 2*accuracy*sum(np.abs(first)+np.abs(second)) + 4*accuracy**2
        den_error = 8*accuracy
        assert abs(den)>den_error
        ratios = [(num+sign*num_error)/(den+other*den_error)
                  for sign in (-1,1) for other in (-1,1)]
        return [min(ratios),max(ratios)]
    boxes = [allowed_offset(centers[0], line) for line in centers[1:]]
    assert boxes[0][0] > boxes[1][1]
    diag, bonds = matrices(c, "even")
    _, vecs = np.linalg.eigh(diag - 2*c["packet_hopping"]*bonds)
    occupancy = vecs[0, 0] ** 2
    pulse_data = {}
    for hel in ("even","odd"):
        fine = pulse(c, hel, 2*c["midpoint_steps"])
        coarse = pulse(c, hel, c["midpoint_steps"])
        assert abs(fine["displacement"]-coarse["displacement"]) < 2e-5
        assert abs(fine["work_residual"]) < 3e-8 and fine["excited_relative_probability"] < 2e-6
        pulse_data[hel] = fine
    return {"common_offset_intervals_three_momenta":boxes,"rest_energy_even_odd":zero.tolist(),"exchange_clock_gap":gap,
            "inverse_band_inertia_even_odd":curvature.tolist(),"inertia_even_odd":(1/curvature).tolist(),
            "same_force_acceleration_ratio_even_over_odd":curvature[0]/curvature[1],
            "even_coincident_probability":occupancy,
            "extra_translation_delta_even_inverse_mass":2*c["extra_coincident_translation"]*occupancy,
            "common_shell_rest_offset":offset,"common_shell_speed_squared":rest[0]*curvature[0],
            "heldout":candidates,"force":c["center_kick"]/c["pulse_time"],"packet_pulse":pulse_data}


def compare(current, saved):
    if isinstance(current, dict):
        assert current.keys() == saved.keys()
        for k in current:
            compare(current[k], saved[k])
    else:
        np.testing.assert_allclose(current, saved, atol=2e-12, rtol=3e-10)


if __name__ == "__main__":
    result = evaluate(json.loads((BASE/"inputs.json").read_text(encoding="utf8")))
    out = BASE/"results.json"
    if "--check" in sys.argv:
        compare(result, json.loads(out.read_text(encoding="utf8")))
        print("3364 exchange bands, impulse and joint-dispersion check passed")
    else:
        out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
