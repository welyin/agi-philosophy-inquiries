"""十八维钟、两能量位置及三档工作仓的联合复核。--check 核对冻结结果。"""
import argparse
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def scalar_page(h, k, t):
    omega = math.sqrt(h*h + 8*k*k)
    return (np.exp(-.5j*h*t) * (math.cos(omega*t/2) + 1j*h/omega*math.sin(omega*t/2)) - 1)/2


def propagate(k, d, g, t, start, delta):
    page = np.array([[0., k, 0.], [k, 0., k], [0., k, 0.]])
    location = np.diag([0., 1., 0.])
    central = d * np.kron(np.diag([1., -1.]), np.eye(3))
    for n in (1, 2):
        central[n, 3+n-1] = central[3+n-1, n] = g
    hopping = np.kron(page, np.eye(6)) + np.kron(location, central)
    onsite = np.array([(1 if s == 0 else 1+delta) + n*delta for s in range(2) for n in range(3)])
    energies = np.tile(onsite, 3)
    assert np.max(np.abs((energies[:, None] - energies[None, :])*hopping)) < 1e-12
    initial_index = 3*start + 1
    energy, basis = np.linalg.eigh(hopping)
    state = basis @ (np.exp(-1j*t*energy) * basis[initial_index].conj())
    assert abs(np.linalg.norm(state)-1) < 1e-12
    assert np.max(np.abs((energies-onsite[initial_index]) * state)) < 1e-12
    return state.reshape(3, 6)


def round_float(v):
    return round(float(v), 12)


def case(k, d, g, t, start, delta):
    bypass = propagate(k, d, 0., t, start, delta)
    active = propagate(k, d, g, t, start, delta)
    stay = 3*start + 1
    change = 3 if start == 0 else 2
    sign = 1 if start == 0 else -1
    u0, u1, v1 = bypass[2, stay], active[2, stay], active[2, change]
    lam = math.hypot(d, g)
    f = scalar_page(lam, k, t)
    assert np.allclose([u0, u1, v1], [scalar_page(sign*d, k, t), f.real + 1j * sign*d/lam*f.imag, 1j*g/lam*f.imag])
    cross = u0.conjugate()*u1
    p0 = abs(u0)**2
    p1 = abs(u1)**2 + abs(v1)**2
    transfer = abs(v1)**2
    # Joint detection: right endpoint, work amount, and Y, with balanced GHZ.
    counts = {}
    for name, j in (("unchanged",stay),("changed",change)):
        a, b = bypass[2, j], active[2, j]
        counts[name] = [round_float(abs(a+sgn*1j*b)**2/4) for sgn in (1, -1)]
    assert abs(abs(cross)**2 - p0*(p1-transfer)) < 1e-12
    mean_change = sum(abs(x)**2 for x in active[:, change])/2
    return {
        "R_given_bypass": round_float(p0), "R_given_active": round_float(p1),
        "R_all_starts": round_float((p0+p1)/2), "R_and_transfer_given_active": round_float(transfer),
        "R_and_transfer_all_starts": round_float(transfer/2),
        "R_unnormalized_cross_real_imag": [round_float(cross.real), round_float(cross.imag)],
        "R_work_and_quadrature_probabilities_plus_i_then_minus_i": counts,
        "balanced_all_pages_net_work_in_rungs": round_float(-sign*mean_change),
        "L_M_R_transfer_all_starts": [round_float(abs(z)**2/2) for z in active[:,change]],
        "sign_certified_for_common_time_error_kappa_t_less_than": round_float(abs(cross.imag)),
    }


def calculate():
    static = json.loads((HERE.parent/"../archive_1855_1892/1865"/"results.json").read_bytes())["static"]
    delta = static["K"]-1
    cases = {}
    for name, d, g, t in (("primary", .5, 1., 4.), ("commensurate", 1., 3*math.sqrt(5)/2, math.pi)):
        cases[name] = {s: case(1., d, g, t, i, delta) for i,s in enumerate(("A1","B1"))}
        a,b=cases[name]["A1"],cases[name]["B1"]
        assert a["R_and_transfer_all_starts"] == b["R_and_transfer_all_starts"]
        assert a["R_unnormalized_cross_real_imag"][1] == -b["R_unnormalized_cross_real_imag"][1]
    sharp = cases["commensurate"]["A1"]
    assert np.allclose([sharp["R_all_starts"], sharp["R_and_transfer_all_starts"],
                        sharp["R_unnormalized_cross_real_imag"][1]], [float(F(34,81)), float(F(40,441)), -float(F(16,189))])
    return {"units":"kappa=1, t measured in inverse kappa, onsite A=1, B=K, positive work rung=K-1",
            "source_K":static["K"], "cases":cases}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    frozen = (json.dumps(calculate(), indent=2, allow_nan=False)+"\n").encode()
    target = HERE/"independent_results.json"
    if args.check:
        if target.read_bytes() != frozen:
            raise SystemExit("2398 independent file mismatch")
    else:
        with target.open("xb") as stream:
            stream.write(frozen)
    print("2398 independent", hashlib.sha256(frozen).hexdigest()[:12])
