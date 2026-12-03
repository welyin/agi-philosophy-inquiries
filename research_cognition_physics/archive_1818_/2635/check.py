"""Cross-check the finite-radius entropy filter, heat density, and directed family count."""
import argparse
import hashlib
import json
import math
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def log_coefficient(order, fermion):
    def free_energy(n):
        if fermion:
            return (7 + 30 * n * n) / (1440 * n ** 3)
        return 1 / (360 * n ** 3)
    n = F(order)
    return (n * free_energy(F(1)) - free_energy(n)) / (n - 1)


def mode_counts(case):
    ordinary, mirror = case["ordinary_families"], case["mirror_families"]
    scalar = case["real_scalar_components"]
    weyl = (ordinary + mirror) * 15
    directed = 420 * (ordinary - mirror)
    g = scalar + F(7, 4) * weyl
    b2, b3 = (scalar * log_coefficient(n, False) + weyl * log_coefficient(n, True) for n in (2, 3))
    inferred = (768 * b2 - 4 * g) / 24
    assert inferred == weyl and g - 7 * inferred / 4 == scalar
    assert 1944 * b3 == 1728 * b2 - g
    spare = weyl - F(abs(directed), 28)
    assert spare == 30 * min(ordinary, mirror)
    return {"g": str(g), "b2": str(b2), "b3": str(b3), "directed_noise": directed,
            "total_weyl": weyl, "weyl_components_beyond_net_family": str(spare)}


def verify(spec):
    parent = json.loads((ROOT.parent / "2632/results.json").read_text(encoding="utf-8"))
    assert parent["charged_matter_from_full_exterior_menu"]["primitive_kernel_in_Q_u_d_L_e_order"] == [1] * 5
    dimensions, charges = [6, 3, 3, 2, 1], [1, -4, 2, -3, 6]
    weights = [sum(d * q ** 4 for d, q in zip(dimensions, charges) if q * sign > 0)
               for sign in (1, -1)]
    assert weights == [1350, 930] and sum(dimensions) == 15
    radii = spec["radius_ratios"]
    taps = [8, -14, 7, -1]
    for exponent in (0, 1, 2):
        assert sum(w * r ** exponent for w, r in zip(taps, radii)) == 0
    assert sum(i * w for i, w in enumerate(taps)) == -3
    coeffs = [log_coefficient(n, fermion) for n in spec["orders"] for fermion in (False, True)]
    assert coeffs == [F(1, 192), F(31, 768), F(1, 243), F(17, 486)]
    first, second = mode_counts(spec["illustration"]), mode_counts(spec["comparison"])
    assert [first[k] for k in ("g", "b2", "b3")] == [second[k] for k in ("g", "b2", "b3")]
    assert first["directed_noise"] != second["directed_noise"]
    # Vary all three nuisance terms without modifying the extracted logarithmic coefficient.
    for b in [F(first["b2"]), F(first["b3"])]:
        for a, linear, const in [(1.3, 0.28, 0.6), (2.1, -0.05, 0.9)]:
            samples = [a * r * r + linear * r + const - float(b) * math.log(r / 0.4) for r in radii]
            extracted = sum(x * y for x, y in zip(taps, samples)) / (3 * math.log(2))
            assert abs(extracted - float(b)) < 1e-12
    per_ball = float(F(spec["per_radius_entropy_error"]))
    error_b = sum(map(abs, taps)) * per_ball / (3 * math.log(2))
    error_n = (768 * error_b + 4 * float(F(spec["flat_thermal_count_error"]))) / 24
    return {"entropy_log_scalar_weyl_at_2_then_3": list(map(str, coeffs)),
            "ordinary_three_model": first, "two_ordinary_one_mirror_model": second,
            "heat_and_second_renyi_predict_third": "1944 b3 = 1728 b2 - g",
            "inferred_weyl_absolute_error_in_sample_window": round(error_n, 9),
            "illustration_is_model_data": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = verify(json.loads((ROOT / "inputs.json").read_text(encoding="utf-8")))
    path = ROOT / "results.json"
    if args.check:
        assert result == json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print("PASS", hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12])
