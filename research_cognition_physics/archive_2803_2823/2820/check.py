"""Round 2820. Recompute the two fixed-coefficient electroweak holdouts."""
import argparse
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss


ROOT = Path(__file__).resolve().parent


def unitary(hamiltonian, time):
    values, basis = np.linalg.eigh(hamiltonian)
    return (basis * np.exp(-1j * time * values)) @ basis.conj().T


def conversion(mass, data, order):
    points, weights = leggauss(order)
    u = (1 + points) / 2
    p, radius = data["conversion_packet_centre"], data["conversion_packet_radius"]
    density = weights * u**2 * (1 - u**2) ** (2 * data["radial_amplitude_power"])
    density /= density.sum()
    k2 = p**2 + (radius * u[:, None])**2 + 2 * p * radius * u[:, None] * points
    energy = np.sqrt(mass**2 + k2)
    t0 = np.pi * data["conversion_time_over_pi"]
    t = t0 + data["conversion_time_halfwidth"] * points
    response = np.sin(t[:, None, None] * energy) * (mass / energy)
    overlap = np.einsum("tij,i,j->t", response, density, weights / 2)
    return float(np.dot(weights, overlap**2) / 2)


def near_degenerate_bounds(mass, scale, data):
    # Duhamel on the source packet and an orthogonal projection on all three receivers.
    p, d = data["conversion_packet_centre"], data["conversion_packet_radius"]
    dm = scale * data["mass_matrix_norm_tolerance"]
    t0 = np.pi * data["conversion_time_over_pi"]
    width = data["conversion_time_halfwidth"]
    e0 = np.hypot(mass, p)
    central = (mass * np.sin(e0 * t0) / e0) ** 2
    radius = 2 * ((t0 + width) * (d + dm) + e0 * width)
    read = 2 * data["higgs_tests_families"] * data["raw_probability_error"]
    return [float(max(0, central - radius - read)), float(min(1, central + radius + read))]


def creators(count):
    size = 2**count
    out = []
    for i in range(count):
        a = np.zeros((size, size), complex)
        for state in range(size):
            if not (state >> i) & 1:
                lower = state & ((1 << i) - 1)
                a[state | (1 << i), state] = (-1) ** lower.bit_count()
        out.append(a)
    return np.array(out)


def current_test(mass, data):
    p, field = data["weak_packet_centre"], data["neutral_potential"]
    t = np.pi * data["weak_phase_over_pi"] / field
    h = np.array([[-p, mass], [mass, p]])
    l = np.diag([1.0, 0.0])
    eig, vec = np.linalg.eigh(h)
    neg, pos = vec.T
    zero = np.zeros(2)
    source = np.r_[pos, pos] / np.sqrt(2)
    bright = np.exp(-1j * eig[1] * t) * source
    create = creators(4)

    def make(f):
        return np.einsum("i,ijk->jk", f, create)

    vac = np.eye(16, dtype=complex)[:, 0]
    blank = make(np.r_[neg, zero]) @ make(np.r_[zero, neg]) @ vac
    filled = make(source) @ blank
    number = make(bright) @ make(bright).conj().T
    values = {}
    for name, operator in (("source_off", 0 * l), ("standard", l), ("vectorlike", np.eye(2))):
        h4 = np.zeros((4, 4), dtype=complex)
        h4[:2, :2], h4[2:, 2:] = h + field * operator, h
        many_body = sum(h4[i, j] * create[i] @ create[j].conj().T
                        for i in range(4) for j in range(4))
        evolve = unitary(many_body, t)
        measured = [float(np.vdot(v, number @ v).real) for v in (evolve @ blank, evolve @ filled)]
        predicted = float(abs(np.vdot(bright, unitary(h4, t) @ source))**2)
        assert abs(measured[1] - measured[0] - predicted) < 1e-10
        values[name] = {"blank": measured[0], "with_packet": measured[1], "difference": predicted}
    return values


def evaluate(d):
    v = d["higgs_holdout"]
    conversion_readings = {}
    for species, m0 in zip(("neutral", "charged"), d["masses_at_unit_higgs"]):
        results = {}
        for model, scale in (("standard", v), ("vectorlike", v**2)):
            m = m0 * scale
            q = conversion(m, d, 32)
            assert abs(q - conversion(m, d, 24)) < 2e-11
            bounds = near_degenerate_bounds(m, scale, d)
            assert bounds[0] <= q <= bounds[1]
            results[model] = {"mass": m, "conversion_readout": q, "certified_interval": bounds}
        gap = results["standard"]["certified_interval"][0] - results["vectorlike"]["certified_interval"][1]
        assert gap > 0.035
        results["certified_separation"] = gap
        conversion_readings[species] = results
    p = d["weak_packet_centre"] - d["weak_packet_radius"]
    mass = d["masses_at_unit_higgs"][0] + d["mass_matrix_norm_tolerance"]
    leakage = np.sqrt((1 - p / np.hypot(p, mass)) / 2)
    phase_error = d["integrated_phase_error"]
    amp_error = d["actual_packet_amplitude_error"]
    ticket = 2 * d["raw_probability_error"]
    phase = np.pi * d["weak_phase_over_pi"]
    s_min = max(0, 1 - ((phase + phase_error) * leakage)**2 / 4 - amp_error)**2 - ticket
    v_max = (np.sin(phase_error / 2) + amp_error)**2 + ticket
    assert s_min - v_max > 0.96
    current = current_test(d["masses_at_unit_higgs"][0], d)
    assert current["standard"]["difference"] >= s_min and current["vectorlike"]["difference"] <= v_max
    assert abs(current["source_off"]["difference"] - 1) < 1e-10
    # The previously read detector bit can have different distributions under the hypotheses.
    for r in current.values():
        for load in (0.0, 0.31, 0.94, 1.0):
            n = r["with_packet"]
            joint = np.array([[(1-load)*(1-n), (1-load)*n], [load*n, load*(1-n)]])
            assert abs(joint[0, 1] + joint[1, 0] - n) < 1e-12
    return {"higgs": conversion_readings, "right_current": current,
            "leakage_amplitude": float(leakage), "standard_floor": float(s_min),
            "vectorlike_ceiling": float(v_max), "certified_gap": float(s_min - v_max)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = evaluate(json.loads((ROOT / "inputs.json").read_text(encoding="utf-8")))
    serialized = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.write:
        (ROOT / "results.json").write_text(serialized, encoding="utf-8")
    print(serialized, end="")
