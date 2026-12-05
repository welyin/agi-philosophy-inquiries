"""Compare two cuts by trajectory, vacuum modular weight and independent optical transfer."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def optical_readout(transfer, pulse_lo, pulse_hi, late_cut, endpoint):
    # Unit terminal transverse scale, zero terminal expansion. R is constant inside
    # the slab. The Jacobi scale and its first derivative match at both ends.
    frequency = math.sqrt(transfer / 2)
    width = pulse_hi - pulse_lo
    start_size = math.cos(frequency * width)
    start_rate = frequency * math.sin(frequency * width)

    def ray(time):
        if time < pulse_lo:
            return start_size + (time - pulse_lo) * start_rate, start_rate
        if time < pulse_hi:
            phase = frequency * (pulse_hi - time)
            return math.cos(phase), frequency * math.sin(phase)
        return 1.0, 0.0

    size_0, _ = ray(0.0)
    size_1, _ = ray(late_cut)
    assert min(size_0, size_1, start_size) > 0.0 and pulse_hi <= endpoint
    log_area = 2 * math.log(size_1 / size_0)
    nodes, weights = np.polynomial.legendre.leggauss(10)
    correction = 0.0
    knots = sorted(set([0.0, late_cut, pulse_lo, pulse_hi, endpoint]))
    for left, right in zip(knots, knots[1:]):
        for node, weight in zip(nodes, weights):
            time = (left + right + (right - left) * node) / 2
            size, rate = ray(time)
            expansion = 2 * rate / size
            cut_weight = max(time, 0) - max(time - late_cut, 0)
            correction += weight * (right - left) / 2 * cut_weight * expansion**2 / 2
    return log_area, log_area - correction


def cut_result(sign, data, detune):
    # Same two resolved Compton rays as 2484; each pencil uses its own arrival time.
    photon_q = (10 - sign * 8) / 11
    material_q = 5 - photon_q
    rows = [(10 / 11, photon_q, 6 / 11), (45 / 11, material_q, 5 / 11)]
    width = data["affine_halfwidth"]
    ell = data["cut_displacement_scale"]
    kappa = data["curvature_per_source"]
    modular, area, corrected, admitted_weight = 0.0, 0.0, 0.0, 0.0
    for index, (energy, q, px) in enumerate(rows):
        radius = px / q
        time = energy / q
        late = ell * radius**2
        assert 0 <= late < time - width
        # Subtract the two separately integrated, vacuum-subtracted modular weights.
        modular += 2 * math.pi * (q * time - q * (time - late))
        gain = kappa * (data["alternate_material_factor"] if detune and index == 1 else 1)
        raw, linearized = optical_readout(gain * q / (2 * width), time - width,
                                          time + width, late, data["endpoint"])
        area += raw
        corrected += linearized
        if radius <= data["aperture_radius"]:
            admitted_weight += q * radius**2
    archive = json.loads((HERE.parent / "2484/results.json").read_text(encoding="utf-8"))
    name = "positive_z" if sign == 1 else "negative_z"
    expected = archive[name]["radial_moment"]
    assert abs(modular / (2 * math.pi * ell) - expected) < 1e-10
    if not detune:
        assert abs(corrected / (kappa * ell) - expected) < 1e-9
    else:
        assert corrected / (kappa * ell) < expected - 0.01
    return {"modular_difference": round(modular, 10),
            "raw_log_area_difference": round(area, 12),
            "corrected_optical_difference": round(corrected, 12),
            "optically_inferred_weight": round(corrected / (ell * kappa), 10),
            "aperture_modular_difference": round(2 * math.pi * ell * admitted_weight, 10)}


def calculate():
    inputs = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    results = {name: {model: cut_result(sign, inputs, flag)
                      for model, flag in (("common_response", False), ("changed_material_response", True))}
               for name, sign in (("forward_photon", 1), ("backward_photon", -1))}
    prior = json.loads((HERE.parent / "2484/results.json").read_text(encoding="utf-8"))
    positive = results["forward_photon"]["common_response"]["modular_difference"]
    negative = results["backward_photon"]["common_response"]["modular_difference"]
    results["original_label_conditioned_modular_differences"] = [
        round(p * positive + (1 - p) * negative, 10) for p in prior["archived_seed_probabilities"]]
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = json.dumps(calculate(), indent=2) + "\n"
    path = HERE / "results.json"
    if args.check:
        if path.read_text(encoding="utf-8") != result:
            raise ValueError("Nested-cut results differ")
    else:
        path.write_text(result, encoding="utf-8")
    print("2485", hashlib.sha256(result.encode()).hexdigest()[:12])
