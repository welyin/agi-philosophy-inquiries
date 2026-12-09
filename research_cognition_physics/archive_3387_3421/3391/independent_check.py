"""Exact neutral thermal test and exchange-winding limit, with no input from main results."""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "independent_inputs.json").read_text(encoding="utf8"))


def state_counts(modes, length, energy):
    x = math.exp(-2 * length * energy)
    weights = [math.comb(m + modes - 1, modes - 1) ** 2 * x ** m for m in range(81)]
    z = math.fsum(weights)

    def avg(function):
        return math.fsum(w * function(m) for m, w in enumerate(weights)) / z

    mean_m = avg(lambda m: m)
    v = avg(lambda m: 4 * m * (m + modes) / (modes * (modes + 1)))
    heat = 4 * (length * energy) ** 2 * avg(lambda m: (m - mean_m) ** 2)
    return v, heat


def two_flavors(length, energy):
    x = math.exp(-2 * length * energy)
    variance = 8 * x / (1 - x) ** 2
    heat = 4 * (length * energy) ** 2 * x * (1 / (1 + x) ** 2 + 3 / (1 - x) ** 2)
    return variance, heat


def gaussian_limit(spatial_size, time_size, kappa):
    total = 0
    for i in range(spatial_size):
        for j in range(spatial_size):
            for k in range(spatial_size):
                spatial = sum(math.cos(2 * math.pi * s / spatial_size) for s in (i, j, k))
                energy = math.acosh(1 / (2 * kappa) - spatial)
                q = math.exp(-time_size * energy)
                total += 4 * q / (1 - q) ** 2
    return total


def result():
    kappa = CFG["kappa"]
    energy = math.acosh(1 / (2 * kappa))
    readings = []
    for length in CFG["lengths"]:
        for n in CFG["flavors"]:
            v, c = state_counts(n, length, energy)
            if n == 2:
                v2, c2 = two_flavors(length, energy)
                assert math.isclose(v, v2, rel_tol=2e-14)
                assert math.isclose(c, c2, rel_tol=2e-14)
            readings.append({"Nt": length, "flavors": n, "relative_charge_variance": v,
                             "total_charge_variance": 0, "neutral_heat_capacity": c})
    v4 = readings[0]["relative_charge_variance"]
    x = v4 / (v4 + 4 + math.sqrt(16 + 8 * v4))
    recovered = -math.log(x) / (2 * CFG["lengths"][0])
    assert math.isclose(recovered, energy, rel_tol=2e-14)
    heldout = two_flavors(CFG["lengths"][1], recovered)[1]
    return {"energy_unit_open_column": energy, "open_column": readings,
            "Nt6_heat_from_Nt4_relative_charge_only": heldout,
            "four_cubed_periodic_large_N_variance_of_two_tagged_flavors":
                {str(t): gaussian_limit(4, t, kappa) for t in CFG["lengths"]}}


def same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return math.isclose(a, b, rel_tol=5e-13, abs_tol=1e-24)


if __name__ == "__main__":
    record = result()
    destination = HERE / "independent_results.json"
    if "--check" in sys.argv:
        assert same(record, json.loads(destination.read_text(encoding="utf8")))
        print("Neutral charge sectors and thermal holdout verified.")
    else:
        destination.write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
