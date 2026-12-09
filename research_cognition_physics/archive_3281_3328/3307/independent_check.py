"""Finite mass mirror coupled to an autonomous exchange doublet; hbar=1."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss


HERE = Path(__file__).resolve().parent
P = json.loads((HERE / "independent_inputs.json").read_text(encoding="utf-8"))


def boundary_angle():
    lo, hi = math.pi / 2, 3 * math.pi / 4
    for _ in range(55):
        mid = (lo + hi) / 2
        if math.sin(mid) + mid * math.cos(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def splitting(n, pump):
    det = P["atom_frequency"] - P["cavity_frequency"] - P["registered_shift"] * n
    return math.sqrt(det**2 + 4 * pump * P["vacuum_exchange"]**2)


def fixed_wall(n, pump, length, duration):
    gap = splitting(n, pump)
    bright = 4 * pump * P["vacuum_exchange"]**2 / gap**2
    omega, support = P["cavity_frequency"], P["mirror_support_frequency"]
    nodes, weights = leggauss(48)
    times = duration * (nodes + 1) / 2
    force = -omega / length * bright * np.sin(gap * times / 2)**2
    momentum = duration / 2 * np.dot(weights, force * np.cos(support * (duration - times)))
    return {"excitation_probability": bright * math.sin(gap * duration / 2)**2,
            "pressure_change": -omega / length * bright * math.sin(gap * duration / 2)**2,
            "support_filtered_momentum": momentum}


def moving_wall(n, pump, length, duration, order, coupling):
    mass, support = P["mirror_mass"], P["mirror_support_frequency"]
    freq, theta = P["cavity_frequency"], boundary_angle()
    ladder = np.diag(np.sqrt(np.arange(1, order)), 1)
    displacement = (ladder + ladder.T) / math.sqrt(2 * mass * support)
    momentum = 1j * (ladder.T - ladder) * math.sqrt(mass * support / 2)
    q, v = np.linalg.eigh(displacement)
    ratio = length / (length + q)
    # Frequency differences avoid subtracting the large common pump carrier.
    shift = -freq * q / (length + q)
    gamma = coupling * ratio * np.sin(theta * ratio) / math.sin(theta)
    preload = pump * freq / length
    mech = np.diag(support * (np.arange(order) + .5))
    a = mech + (v * (pump * shift + preload * q)) @ v.T
    b = mech + (v * ((pump - 1) * shift + preload * q)) @ v.T
    a += np.eye(order) * P["registered_shift"] * n
    b += np.eye(order) * (P["atom_frequency"] - freq)
    hop = -(v * (math.sqrt(pump) * gamma)) @ v.T
    h = np.block([[a, hop], [hop, b]])
    eig, basis = np.linalg.eigh(h)
    psi = basis @ (np.exp(-1j * (eig - eig[0]) * duration) * basis[0, :])
    pos = psi.reshape(2, order)
    def mean(op):
        return sum(np.vdot(s, op @ s).real for s in pos)
    assert abs(np.vdot(psi, h @ psi) - h[0, 0]) < 1e-10
    assert np.sum(np.abs(pos[:, -2:])**2) < 1e-13
    return np.array([mean(momentum), mean(displacement), np.vdot(pos[1], pos[1]).real])


def calculate():
    theta = boundary_angle()
    c = P["cavity_frequency"] / math.pi
    duration = math.pi / splitting(1, 25)
    geometry = {}
    rows = []
    for length, harmonic in P["geometries_length_longitudinal_index"]:
        x = length * theta / (harmonic * math.pi)
        assert abs(theta / math.pi - x) < 1e-12
        geometry[str(length)] = {"emitter_coordinate": x, "earliest_source_to_right_wall": (length - x) / c,
                                 "first_left_reflection_to_right_wall": (length + x) / c,
                                 "round_trip_time": 2 * length / c}
        for pump in P["pump_numbers"]:
            for n in P["register_numbers"]:
                fixed = fixed_wall(n, pump, length, duration)
                def excess(order):
                    on = moving_wall(n, pump, length, duration, order, P["vacuum_exchange"])
                    background = moving_wall(n, pump, length, duration, order, 0.)
                    return on - background
                lo, high = [excess(order) for order in P["mirror_basis_sizes"]]
                assert max(abs(high - lo)) < 3e-8
                assert abs(high[0] / fixed["support_filtered_momentum"] - 1) < .05
                rows.append({"length": length, "pump": pump, "register": n,
                             "clamped": fixed, "moving_excess_momentum": high[0],
                             "moving_excess_displacement": high[1], "moving_excitation_probability": high[2]})
    return {"mode_angle": theta, "common_stop_time": duration, "propagation_geometry": geometry, "readouts": rows}


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return float(f"{x:.8g}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    result = rounded(calculate())
    out = HERE / "independent_results.json"
    if args.check:
        assert result == json.loads(out.read_text(encoding="utf-8")), "stored results differ"
        print("3307 independent checks passed")
    else:
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
