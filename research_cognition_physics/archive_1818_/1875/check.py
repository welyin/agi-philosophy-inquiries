"""Compare a spatial multiplier and an addressed finite-rank gate on the 1303 source."""

import argparse
import hashlib
import json
import math
import runpy
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SET = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))


def check_close(lhs, rhs, tol=3e-10):
    np.testing.assert_allclose(lhs, rhs, atol=tol, rtol=tol)


def adjacent_collect(frame):
    """Compress k orthonormal columns onto the first k neighboring real orbitals."""
    dim, rank = frame.shape
    rot = np.eye(dim)
    scratch = frame.copy()
    count = 0
    for col in range(rank):
        for i in range(dim - 1, col, -1):
            a, b = scratch[i-1:i+1, col]
            length = math.hypot(a, b)
            if length < 1e-15:
                continue
            plane = np.array([[a, b], [-b, a]]) / length
            scratch[i-1:i+1] = plane @ scratch[i-1:i+1]
            rot[i-1:i+1] = plane @ rot[i-1:i+1]
            count += 1
    check_close(scratch[:rank], np.eye(rank))
    check_close(scratch[rank:], 0)
    check_close(rot.T @ rot, np.eye(dim))
    return rot, count


def profile(order, ratio, original):
    quad, bump = original["gauss"], original["bump"]
    a, p = SET["radius"], SET["wave_number"]
    width = a * ratio
    edges = [-a, -width, 0, width, a]
    intervals = [quad(order, lo, hi) for lo, hi in zip(edges[:-1], edges[1:])]
    z, wz = (np.concatenate(x) for x in zip(*intervals))
    u, wu = quad(order, 0, 1)
    start = abs(z)[:, None]
    r = start + (a - start) * u[None, :]
    base = (a - start) * wu * r * bump(r, a) ** 2
    probs = 2 * math.pi * wz * base.sum(axis=1)
    probs /= probs.sum()
    side = math.pi * wz * (base * (r ** 2 - z[:, None] ** 2)).sum(axis=1)
    side /= side.sum()

    # The three original source functions as real orthonormal columns of a quadrature frame.
    mean_cos = probs @ np.cos(p*z)
    cos_dev = np.cos(p*z) - mean_cos
    sd_cos = math.sqrt(probs @ cos_dev ** 2)
    sd_sin = math.sqrt(probs @ np.sin(p*z) ** 2)
    shape = np.stack([np.ones_like(z), cos_dev/sd_cos, np.sin(p*z)/sd_sin], axis=1)
    V = np.sqrt(probs)[:, None] * shape
    check_close(V.T @ V, np.eye(3))
    theta1 = math.atan2(sd_cos, mean_cos)
    theta2 = math.atan2(sd_sin, math.hypot(mean_cos, sd_cos))
    mask = np.sin(math.pi / 2 * np.minimum(abs(z) / width, 1)) ** 2
    clipped = mask[:, None] * V

    # Three actual addressable orbitals on each side; each vanishes at the interface.
    bank = np.zeros((len(z), 6))
    for which, owned in enumerate([z < 0, z > 0]):
        local, _ = np.linalg.qr(clipped[owned])
        bank[owned, 3*which:3*(which+1)] = local
    coeff = bank.T @ clipped
    left, _, right = np.linalg.svd(coeff, full_matrices=False)
    oriented = left @ right
    frame = bank @ oriented
    err = np.linalg.norm(V - clipped, 2)
    frame_err = np.linalg.norm(V - frame, 2)
    assert frame_err <= 2 * err + 1e-12
    compress, pulses = adjacent_collect(oriented)
    active = np.array([math.cos(theta1), math.sin(theta1), 0.])
    odd = np.eye(3)[:, 2]
    r1 = np.eye(3)
    r1[:2,:2] = [[math.cos(theta1), -math.sin(theta1)],
                 [math.sin(theta1), math.cos(theta1)]]
    for sign in (-1, 1):
        # Forward d=+/-1, d=0 is the full identity. Input starts at the original b mode.
        axes = np.outer(active, active) + np.outer(odd, odd)
        exchange = np.outer(odd, active) + np.outer(active, odd)
        r2 = np.eye(3) + (math.cos(theta2)-1)*axes + 1j*sign*math.sin(theta2)*exchange
        target = r2 @ r1
        check_close(target.conj().T @ target, np.eye(3))
        check_close(V @ target[:,0], np.sqrt(probs) * np.exp(1j*sign*p*z))
        local_op = np.eye(6, dtype=complex)
        local_op[:3,:3] = target
        restored = compress.T @ local_op @ compress
        check_close(restored @ oriented, oriented @ target)
        check_close(restored @ (np.eye(6)-oriented@oriented.T), np.eye(6)-oriented@oriented.T)
    return {
        "ratio": ratio, "lost_frame_norm": err, "actual_frame_distance": frame_err,
        "fock_operator_error_upper": 8 * err * (theta1+theta2),
        "side_mode_loss_from_multiplier": 1 - float(abs(side @ np.exp(1j*p*z)) ** 2),
        "side_mode_lower_from_cosine": float(p**2 * (side @ z**2) / 3),
        "outside_1874_two_mode_probability_of_uncarried_b": math.sin(theta1)**2,
        "theta_even": theta1, "theta_odd": theta2,
        "bank_slots": 6, "adjacent_collection_gates": pulses,
    }


def uv_shell(order):
    # tr[(P(k+q)-P(k))^2] = 2(1 - n(k+q).n(k)), n=(k,m)/sqrt(k²+m²).
    u, w = np.polynomial.legendre.leggauss(order)
    m, q = SET["diagnostic_mass"], SET["diagnostic_transfer"]
    samples = []
    for k in SET["diagnostic_UV_shell_radii"]:
        old = math.sqrt(k*k+m*m)
        new = np.sqrt(k*k+2*k*q*u+q*q+m*m)
        dot = (k*k+k*q*u+m*m)/(old*new)
        angular = 2*math.pi*k*k*(w @ (2*(1-dot)))
        samples.append(round(angular/(8*math.pi*q*q/3), 8))
    return samples


def verify():
    original = runpy.run_path(str(HERE / SET["field_code"]))
    old = json.loads((HERE / SET["calibration"]).read_text(encoding="utf-8"))
    orders = SET["quadrature_orders"]
    runs = [[profile(order, r, original) for r in SET["interface_halfwidth_over_radius"]]
            for order in orders]
    for coarse, fine in zip(*runs):
        for name in fine:
            check_close(coarse[name], fine[name], 2e-7)
        assert fine["side_mode_loss_from_multiplier"] > fine["side_mode_lower_from_cosine"] > 0
        assert fine["outside_1874_two_mode_probability_of_uncarried_b"] > 0
    small = runs[1][-1]
    check_close(math.cos(2*small["theta_odd"]), old["opposite_wave_overlap"], 3e-10)
    return {
        "per_four_component_species_HS_slope_per_integrated_gradient_squared": round(1/(3*math.pi**2), 12),
        "high_momentum_shell_relative_to_limit": uv_shell(64),
        "finite_banks": [{k: (round(float(v), 12) if not isinstance(v, int) else v)
                          for k,v in row.items()} for row in runs[1]],
        "minimum_mode_rank_for_off_plus_minus_one_flavor": 3,
        "three_flavor_common_rank": 9,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    result = verify()
    dest = HERE/"results.json"
    if args.check:
        if result != json.loads(dest.read_text(encoding="utf-8")):
            raise SystemExit("Stored 1875 result differs from computation")
        print("1875 verified", hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12])
    else:
        dest.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
