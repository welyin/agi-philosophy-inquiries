"""Round 2419. Static two-frame loads, finite spatial modes, and the six-face ledger."""
import argparse
import cmath
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path


def frames(load_y, load_z, length):
    left, right = (0, 0, 0), (length, 0, 0)
    rods = [(left, right, load_y + load_z)]
    for axis, load in ((1, load_y), (2, load_z)):
        offset = tuple(length if i == axis else 0 for i in range(3))
        upper_left = offset
        upper_right = tuple(x + dx for x, dx in zip(right, offset))
        rods.extend([
            (upper_left, upper_right, load), (left, upper_left, load),
            (right, upper_right, load), (left, upper_right, -math.sqrt(2) * load),
            (right, upper_left, -math.sqrt(2) * load),
        ])
    return rods


def segment(rod):
    tail, head, load = rod
    length = math.dist(tail, head)
    return tail, head, length, tuple((b - a) / length for a, b in zip(tail, head)), load


def static_balance(rods):
    nodes, tensor = {}, [[0.0] * 3 for _ in range(3)]
    for rod in rods:
        tail, head, length, tangent, load = segment(rod)
        for point, sign in ((tail, 1), (head, -1)):
            force = nodes.setdefault(point, [0.0] * 3)
            for i in range(3):
                force[i] += sign * load * tangent[i]
        for i in range(3):
            for j in range(3):
                tensor[i][j] -= length * load * tangent[i] * tangent[j]
    return max(math.hypot(*v) for v in nodes.values()), max(abs(x) for row in tensor for x in row)


def sinc(x):
    return 1.0 if x == 0 else math.sin(x) / x


def mode(rods, axis, wavenumber, samples=0):
    # For z-weighting use Txx-Tyy; for y-weighting use Txx-Tzz.
    result = 0j
    for rod in rods:
        tail, head, length, tangent, load = segment(rod)
        start, end = wavenumber * tail[axis], wavenumber * head[axis]
        if samples:
            weight = sum(cmath.exp(1j * (start + (end - start) * (i + 0.5) / samples))
                         for i in range(samples)) / samples
        else:
            weight = cmath.exp(0.5j * (start + end)) * sinc(0.5 * (end - start))
        result -= length * load * (tangent[0] ** 2 - tangent[3 - axis] ** 2) * weight
    return result


def output():
    length = 1.75
    directory = Path(__file__).resolve().parent
    old = json.loads((directory.parent / "2418" / "inputs.json").read_text(encoding="utf-8"))
    old_results = json.loads((directory.parent / "2418" / "results.json").read_text(encoding="utf-8"))
    inputs = json.loads((directory / "inputs.json").read_text(encoding="utf-8"))
    spectrum = inputs["spectrum"]
    multiplicities = old["flux_multiplicities"][spectrum]
    totals = old_results["models"][spectrum]
    slots, energy = old["reservoir_sites"], old["total_quanta"]
    by_shape = {4: {}, 6: {}}
    for label, multiplicity in multiplicities.items():
        remaining = energy - 2 - int(label)
        four = multiplicity * math.comb(slots, remaining)
        six = 2 * four + 4 * multiplicity * math.comb(slots, remaining - 1)
        sign = int(inputs["slope_by_octet_energy"][label])
        by_shape[4][sign] = by_shape[4].get(sign, 0) + four
        by_shape[6][sign] = by_shape[6].get(sign, 0) + six
    area_rows = {}
    for shape, total_key in ((4, "four_total"), (6, "six_total")):
        bins = by_shape[shape]
        area_rows[shape] = bins[1], bins[-1], totals[total_key]
    assert area_rows == {4: (1680, 1680, 21924), 6: (4800, 3780, 38092)}
    ratios = {str(g): Fraction(p - n, total) for g, (p, n, total) in area_rows.items()}
    plans = []
    for load_y, load_z in ((1.0, 0.0), (0.0, 1.0), (0.25, 0.75), (-0.5, 1.5)):
        rods = frames(load_y, load_z, length)
        force_error, stress_error = static_balance(rods)
        assert max(force_error, stress_error) < 1e-12
        pair = []
        for axis, load in ((1, load_y), (2, load_z)):
            k = 2 * math.pi / length
            high = mode(rods, axis, k).real
            low = mode(rods, axis, k / 2).imag
            assert abs(high + 2 * length * load) < 1e-12
            assert abs(low - 4 * length * load / math.pi) < 1e-12
            assert abs(mode(rods, axis, k / 2, samples=16384).imag - low) < 1e-8
            pair.append([round(high, 12), round(low, 12)])
        assert abs(pair[0][0] + pair[1][0] + 2 * length * (load_y + load_z)) < 1e-11
        plans.append({"t_y_t_z": [load_y, load_z], "Q_y_cos_Q_y_sin": pair[0],
                      "Q_z_cos_Q_z_sin": pair[1]})
    half_width = length / 20
    high_factor = sinc(2 * math.pi * half_width / length)
    low_factor = sinc(math.pi * half_width / length)
    return {
        "origin": "conditional source model; no measured curvature",
        "force_sign": "positive mechanical tension t=eta times signed link force f",
        "length_in_demo_units": length,
        "calibrated_counts_plus_minus_all": {str(k): list(v) for k, v in area_rows.items()},
        "conditional_mean_f_over_f0": {k: str(v) for k, v in ratios.items()},
        "joint_Qsum_over_eta_L_f0": {k: str(-2 * v) for k, v in ratios.items()},
        "six_face_joint_Qsum_over_eta_L_f0_numeric": round(-2 * float(ratios["6"]), 12),
        "sign_eta_in_primary_outward_force_convention": -1,
        "six_face_Qsum_over_L_f0_primary_outward": str(2 * ratios["6"]),
        "equal_chain_and_distinct_frames": plans,
        "finite_read_kernel_top_hat_half_width_over_L": 0.05,
        "finite_read_factors_cos2pi_sinpi": [round(high_factor, 12), round(low_factor, 12)],
        "same_axis_sinpi_over_cos2pi_point": round(-2 / math.pi, 12),
        "same_axis_sinpi_over_cos2pi_finite": round(-2 * low_factor / (math.pi * high_factor), 12),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    path = Path(__file__).with_name("independent_results.json")
    data = (json.dumps(output(), ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if opts.check:
        if path.read_bytes() != data:
            raise SystemExit("independent results differ")
    else:
        with path.open("xb") as result:
            result.write(data)
    print("2419 independent", hashlib.sha256(data).hexdigest()[:12])
