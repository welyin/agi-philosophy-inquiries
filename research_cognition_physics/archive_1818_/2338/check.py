"""Stroboscopic, sector-resolved energy transfer and coherent intake on one Z2 link."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def bessel(n, x):
    term = (x / 2)**n / math.factorial(n)
    total = term
    for k in range(1, 35):
        term *= -(x / 2)**2 / (k * (n + k))
        total += term
    return total


def crossing():
    low, high = 1.8, 1.9
    for _ in range(55):
        mid = (low + high) / 2
        if bessel(0, mid) > bessel(2, mid):
            low = mid
        else:
            high = mid
    return (low + high) / 2


def unitary(h_freq, t):
    values, vec = np.linalg.eigh(h_freq)
    return (vec * np.exp(-2j * np.pi * t * values)) @ vec.conj().T


def number(x):
    return round(float(np.real(x)), 10)


def calculate():
    source = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    chi = crossing()
    bare = source["bare_J_over_h_Hz"]
    a, f = bare * bessel(1, chi), bare * bessel(0, chi)
    t = source["retained_periods"] / source["drive_Hz"]
    # Site order [L,R] for both. tau_z = n_R-n_L, as in the paper.
    z = np.diag([1., -1.])
    x = np.array([[0., 1.], [1., 0.]])
    eye = np.eye(2)
    zz = np.kron(z, eye)
    tx = np.kron(eye, x)
    hop = np.kron(x, -z)
    g = zz @ tx
    plus = np.array([1., 1.]) / np.sqrt(2)
    minus = -z @ plus
    left, right = eye
    start = [np.kron(left, plus), np.kron(left, minus)]
    end = [np.kron(right, minus), np.kron(right, plus)]
    b = 2 * f
    field = -f * tx
    exchange = -a * hop
    bias = b * zz / 2
    h = field + exchange + bias
    np.testing.assert_allclose(h @ g, g @ h)
    u = unitary(h, t)
    sec = {}
    for idx, sign in enumerate([1, -1]):
        state = start[idx]
        final = u @ state
        p = abs(np.vdot(end[idx], final))**2
        d = b / 2 - sign * f
        omega = np.hypot(a, d)
        p_formula = (a / omega * np.sin(2 * np.pi * omega * t))**2
        np.testing.assert_allclose(p, p_formula)
        changes = [np.vdot(final, v @ final).real - np.vdot(state, v @ state).real
                   for v in (field, exchange, bias)]
        np.testing.assert_allclose(changes, [2*sign*f*p, (b-2*sign*f)*p, -b*p], atol=1e-10)
        sec[str(sign)] = {"matter_right_and_electric_flip": number(p),
            "electric_hopping_tilt_energy_changes_over_h_Hz": list(map(number, changes))}
    minus_projector = (np.eye(4) - g) / 2
    hidden = source["hidden_opposite_sector_tilt_multiplier"] * b * minus_projector @ zz
    modified = unitary(h + hidden, t)
    np.testing.assert_allclose(modified @ start[0], u @ start[0], atol=1e-12)
    # Same positive-sector capacity, changed negative-sector capacity; hidden term
    # also vanishes at zero challenge tilt, including for coherent superpositions.
    hidden_p = abs(np.vdot(end[1], modified @ start[1]))**2
    # Explicit optional coherent load. Use M=0 off with exactly one half frequency
    # cycle in the same three drive periods, M=1 at the compensating tilt.
    off_d = np.sqrt((1 / (2*t))**2 - a**2)
    off_b = 2 * (f + off_d)
    off_u = unitary(exchange + field + off_b * zz / 2, t)
    sel_u = np.kron(np.diag([1., 0.]), off_u) + np.kron(np.diag([0., 1.]), u)
    phases = np.kron(np.diag([-1., -1j]), np.eye(4))
    right_proj = np.kron(np.diag([0., 1.]), eye)
    erase = np.kron(eye, np.eye(4)-right_proj) + np.kron(x, right_proj)
    source_cols = np.kron(eye, start[0].reshape(-1, 1))
    actual = erase @ phases @ sel_u @ source_cols
    ideal = np.stack([np.kron(left, start[0]), np.kron(left, end[0])], axis=1)
    overlap = ideal.conj().T @ actual
    s = np.sin(2*np.pi*a*t)
    np.testing.assert_allclose(overlap, np.diag([1,s]), atol=1e-12)
    return {"round":2338, "ideal_common_chi":number(chi), "effective_Ja_Jf_over_h_Hz":[number(a),number(f)],
        "new_matter_tilt_b_over_h_Hz":number(b), "three_drive_periods_ms":number(t*1e3),
        "ideal_full_quarter_time_ms":number(1e3/(4*a)), "sectors":sec,
        "hidden_rule_opposite_sector_right_probability":number(hidden_p),
        "conditional_memory_off_tilt_over_h_Hz":number(off_b),
        "coherent_intake_partner_fidelity":number(abs(np.trace(overlap)/2)**2),
        "coherent_intake_worst_input_target_overlap_squared":number(s*s),
        "old_array_disorder_over_new_compensation":number(1000*source["array_tilt_disorder_one_sigma_kHz"]/b),
        "experiments_newly_performed":0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(), indent=2, allow_nan=False) + "\n").encode("utf8")
    out = HERE / "results.json"
    if args.check:
        if data != out.read_bytes():
            raise SystemExit("2338 replay mismatch")
    else:
        with out.open("xb") as file:
            file.write(data)
    print("2338", hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
