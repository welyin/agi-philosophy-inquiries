"""Recompute the printed-settings comparison and the pressure/work holdouts."""
import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
GAMMA = 0.577215664901532860606512


def h(z):
    """exp(z) E1(z), by its convergent small-positive-z series."""
    term = -z
    series = term
    for k in range(2, 60):
        term *= -z / k
        series += term / k
    return math.exp(z) * (-GAMMA - math.log(z) - series)


def integral(z, density, n=4096):
    # x=z*(exp(u)-1) removes the factor 1/(x+z). The tail past x=55
    # is negligible here because every requested density decays exponentially.
    top = math.log1p(55 / z)
    step = top / n
    def value(i):
        return density(z * math.expm1(i * step))
    odd = sum(value(i) for i in range(1, n, 2))
    even = sum(value(i) for i in range(2, n, 2))
    return step * (value(0) + value(n) + 4 * odd + 2 * even) / 3


def output():
    source = DATA["article"]
    campaign = source["height_campaign"]
    statics = []
    for bond in campaign["bond_range"]:
        z = bond / 8
        center = h(z)
        ratio = h(2*z) / center
        assert abs(integral(z, lambda x: math.exp(-2*x)) / center - ratio) < 1e-11
        lower = math.exp(z - 1/center)
        assert lower < ratio < 1
        statics.append({"bond":bond, "pressure_weighted_to_center": round(ratio,10),
                        "curvature_jensen_lower":round(lower,10)})
    z = DATA["numerics"]["example_bond"] / 8
    def wider_at(s,t):
        return integral(z,lambda x: math.exp(-s*x)*(-math.expm1(-t*(1+.7*x)/(1+.2*x))))
    rows = []
    for t in DATA["numerics"]["response_times"]:
        weighted = integral(z,lambda x: math.exp(-x)*math.exp(-x)*
                                  (-math.expm1(-t*(1+.7*x)/(1+.2*x))))
        observed = wider_at(2,t)
        step = 1e-4
        by_width = (wider_at(1+step,t)-wider_at(1-step,t))/(2*step)
        by_curvature = -integral(z,lambda x: x*math.exp(-x)*
                                     (-math.expm1(-t*(1+.7*x)/(1+.2*x))))
        assert abs(weighted-observed) < 1e-12
        assert abs(by_width-by_curvature) < 5e-8
        rows.append({"time":t,"narrow_height": round(wider_at(1,t),10),
                     "weighted_or_wide_height":round(observed,10),
                     "width_slope":round(by_curvature,10)})
    f4 = source["figure_4"]
    f10 = source["figure_10"]
    narrow = f4["waist_um"]
    nominal = campaign["waist_bounds_um"][1]
    overlap = 4/27  # weighted quartic local compliance feature
    return {"static_endpoints":statics,"dynamic_demonstration":rows,
            "same_incident_power_W":f4["incident_power_W"],
            "fig10_overdrive":round(f10["incident_power_W"]/f10["threshold_power_W"]-1,10),
            "ideal_wide_um":round(narrow*math.sqrt(2),10),
            "static_nominal_wide_relative_error_upper":round(2*narrow**2/nominal**2-1,10),
            "height_time_factor_at_wide":round(2**(1/6),10),
            "curvature_time_factor_at_wide":round(math.sqrt(2),10),
            "inhomogeneous_extra_reversible_energy_per_epsilon_F2":round(overlap**2/2,10)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = output()
    data = json.dumps(results, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    name = HERE / "results.json"
    record = data.encode("utf-8")
    if args.check:
        if name.read_bytes() != record:
            raise SystemExit("stored and recomputed results differ")
    else:
        name.write_bytes(record)
    print("2553 main", hashlib.sha256(record).hexdigest()[:12])
