"""Replay three named physical exchange tests on the same four-spin singlet."""
import argparse
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PARAM = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
sys.dont_write_bytecode = True
EYE = np.eye(2, dtype=complex)


def rounded(value):
    return round(float(value), 11) + 0.0


def same(left, right):
    np.testing.assert_allclose(left, right, rtol=1e-11, atol=1e-12)


def actual_bonds():
    spec = importlib.util.spec_from_file_location("four_spin_material", HERE.parent / "../archive_2198_2240/2229/check.py")
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    basis, (p16, q16) = old.material()
    r16 = p16 @ q16 @ p16
    projected = []
    for name, full in zip(("P", "Q", "R"), (p16, q16, r16)):
        direct = np.zeros((16, 16))
        i, j = (slot - 1 for slot in PARAM["physical_bonds"][name])
        for index in range(16):
            bits = list(f"{index:04b}")
            bits[i], bits[j] = bits[j], bits[i]
            direct[int("".join(bits), 2), index] = 1
        same(full, direct)
        bond = basis.T @ full @ basis
        same(full @ basis, basis @ bond)
        same(bond @ bond, EYE)
        projected.append(bond.astype(complex))
    p, q, r = projected
    same(p + q + r, 0)
    for a, b in ((p, q), (q, r), (r, p)):
        same(np.trace(a @ b) / 2, -0.5)
    return p, q, r


def pulse(axis, angle):
    return math.cos(angle) * EYE - 1j * math.sin(angle) * axis


def projector(axis, sign):
    return (EYE + sign * axis) / 2


def apply_channel(kraus, rho):
    return sum(k @ rho @ k.conj().T for k in kraus)


def probability(effect, rho):
    return float(np.trace(effect @ rho).real)


def wrong_and_arrived(kraus, axis):
    return sum(probability(projector(axis, -sign),
                           apply_channel(kraus, projector(axis, sign)))
               for sign in (-1, 1)) / 2


def bell_and_arrived(kraus):
    bell = np.array([1, 0, 0, 1], dtype=complex) / math.sqrt(2)
    return sum(abs(np.vdot(bell, np.kron(k, EYE) @ bell)) ** 2 for k in kraus)


def test_three_bonds(bonds):
    p, q, r = bonds
    y = (q @ p - p @ q) / (1j * math.sqrt(3))
    eps = PARAM["training_error"]
    all_rows = {}
    for s in (PARAM["equal_training_example_arrival"], PARAM["lossy_example_arrival"]):
        rows = {}
        axes = {"fixed_R": (r, 4 / 3), "perpendicular_to_R_in_plane": ((p - q) / math.sqrt(3), 4),
                "normal_to_plane": (y, 1)}
        for name, (axis, factor) in axes.items():
            angle = math.asin(math.sqrt(factor * eps / s))
            kraus = [math.sqrt(s) * pulse(axis, angle)]
            errors = [wrong_and_arrived(kraus, a) for a in bonds]
            same(errors[:2], [eps, eps])
            expected = {"fixed_R": 0, "perpendicular_to_R_in_plane": 4 * eps,
                        "normal_to_plane": eps}[name]
            same(errors[2], expected)
            f = bell_and_arrived(kraus)
            same(f, s - factor * eps)
            rows[name] = {"wrong_P_Q_R_all_ready": list(map(rounded, errors)),
                          "arrived_and_Bell": rounded(f)}
        all_rows[str(s)] = rows
    # A lossy, nonunital instrument with input-dependent acceptance and complex Kraus entries.
    raw = [np.array([[1, .3j], [.2, 0]]), np.array([[.2, 0], [.2j, .4]])]
    total = sum(k.conj().T @ k for k in raw)
    kraus = [k / math.sqrt(1.2 * np.linalg.eigvalsh(total)[-1]) for k in raw]
    s = probability(EYE, apply_channel(kraus, EYE / 2))
    ep, eq, er = [wrong_and_arrived(kraus, a) for a in bonds]
    f = bell_and_arrived(kraus)
    assert (math.sqrt(ep)-math.sqrt(eq))**2 <= er <= (math.sqrt(ep)+math.sqrt(eq))**2
    assert max(ep, eq) <= s-f <= 2*(ep+eq)
    all_rows["input_dependent_arrival"] = {
        "arrival_for_Q_plus_minus": [rounded(probability(EYE, apply_channel(kraus, projector(q, h))))
                                      for h in (1, -1)],
        "balanced_arrival": rounded(s), "wrong_P_Q_R": list(map(rounded, (ep, eq, er))),
        "arrived_and_Bell": rounded(f)}
    return all_rows


def paid_direction(bonds):
    p, q, _ = bonds
    eps = PARAM["training_error"]
    theta = math.asin(math.sqrt(4*eps/3))
    j = PARAM["gap_in_work_units_for_replay"]
    natural = j * projector(q, -1)
    debit = PARAM["charge_work_steps"]
    dim = PARAM["work_ladder_top"] + 1
    lower = np.eye(dim, k=debit)
    wage = np.diag(np.arange(dim))
    initial = np.kron(natural, np.eye(dim)) + np.kron(EYE, wage)
    final = initial + debit * np.eye(2*dim)
    half = pulse(p, math.pi * PARAM["oriented_P_pulse_angle_over_pi"])
    rows = {}
    models = []
    for direction in (1, -1):
        u = pulse(q, direction * theta)
        models.append(u)
        transfer = np.kron(u, lower)
        same(final @ transfer, transfer @ initial)
        same(transfer.conj().T @ transfer, np.kron(EYE, lower.T @ lower))
        position = u @ projector(p, 1) @ u.conj().T
        after = half @ position @ half.conj().T
        hit = probability(projector(q, 1), after)
        before_e, after_e = (probability(natural, rho) for rho in (position, after))
        same(before_e, 3*j/4)
        same(hit, 9/32 + direction * math.sqrt(11)/16)
        same(after_e-before_e, j*(-1/32-direction*math.sqrt(11)/16))
        rows[str(direction)] = {
            "Q_plus_after_directed_P": rounded(hit), "bare_energy_before_over_J": rounded(before_e/j),
            "bare_energy_after_over_J": rounded(after_e/j),
            "mean_pulse_work_to_spins_over_J": rounded((after_e-before_e)/j),
            "wrong_P_Q_R": list(map(rounded, (wrong_and_arrived([u], a) for a in bonds)))}
    for a in bonds:
        for b in bonds:
            for h in (1, -1):
                for out in (1, -1):
                    vals = [probability(projector(b, out), apply_channel([u], projector(a, h)))
                            for u in models]
                    same(*vals)
    plus, minus = models
    average = [u/math.sqrt(2) for u in models]
    fresh = [u @ v/2 for u in models for v in models]
    locked = [u @ u/math.sqrt(2) for u in models]
    opposite = [v @ u / math.sqrt(2) for u, v in ((plus, minus), (minus, plus))]
    f = list(map(bell_and_arrived, (average, fresh, locked, opposite)))
    same(f, [11/12, 61/72, 25/36, 1])
    rows["unread_sign_each_once_fresh_twice_locked_twice_anticorrelated_twice_Bell"] = list(map(rounded, f))
    # Complex, partially dephasing test, including imperfect acceptance.
    s = PARAM["lossy_example_arrival"]
    kset = [math.sqrt(s*.8)*plus, math.sqrt(s*.2)*minus]
    z = .8*np.exp(-2j*theta)+.2*np.exp(2j*theta)
    sig = half @ apply_channel(kset, projector(p, 1)) @ half.conj().T
    ep = wrong_and_arrived(kset, p)
    signed_read = probability(projector(q, 1), sig) / s
    x = 1 - 8*ep/(3*s)
    y = (7/16-3*x/16-signed_read)*8/3
    same(x+1j*y, z)
    # Each eigenvalue of Q/2 differs by one in the coherence.
    correct = pulse(q, np.angle(z)/2)
    corrected_f = bell_and_arrived([correct @ k for k in kset])
    same(corrected_f, s*(1+abs(z))/2)
    rows["partially_dephased_lossy"] = {
        "arrival": s, "wrong_P_all_ready": rounded(ep), "directed_Q_plus_given_arrival": rounded(signed_read),
        "recovered_Re_Im_z": [rounded(x), rounded(y)], "corrected_joint_Bell": rounded(corrected_f)}
    return rows


def run():
    bonds = actual_bonds()
    n = PARAM["ideal_zero_error_count_per_bond"]
    alpha = PARAM["family_error_probability"]
    upper = -math.expm1(math.log(alpha/2)/n)
    return {"three_bond_tests": test_three_bonds(bonds), "direction_and_work": paid_direction(bonds),
            "zero_count_design": {"trials_each": n, "family_coverage_at_least": 1-alpha,
                                  "each_wrong_upper": rounded(upper),
                                  "untrained_R_wrong_upper": rounded(4*upper),
                                  "arrived_and_Bell_shortfall_from_s_upper": rounded(4*upper)}}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    output = (json.dumps(run(), indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    path = HERE / "results.json"
    if cli.parse_args().check:
        if json.loads(path.read_bytes()) != json.loads(output):
            raise SystemExit("2248 saved result differs")
    else:
        path.write_bytes(output)
    print("2248 fixed physical bonds", hashlib.sha256(output).hexdigest()[:12])
