"""Rebuild both probe channels from twelve actual input words, including interval tests."""
import argparse
from itertools import product
import json
import math
from pathlib import Path


def swap_edge(box, excited, bottom):
    if box == bottom and excited:
        return bottom + 1, 0
    if box == bottom + 1 and not excited:
        return bottom, 1
    return box, excited


def old_output(populations, low, high):
    high_mean = 0
    for r, i, j in product(range(3), range(2), range(2)):
        weight = populations[r] * (low if i else 1-low) * (high if j else 1-high)
        intermediate, _ = swap_edge(r, i, 0)
        _, measured = swap_edge(intermediate, j, 1)
        high_mean += measured*weight
    return high_mean


def fresh_output(populations, excited, index):
    mean = 0
    for r, i in product(range(3), range(2)):
        _, measured = swap_edge(r, i, index)
        mean += measured*populations[r]*(excited if i else 1-excited)
    return mean


def endpoints(pair):
    (p0, f0), (p1, f1) = sorted(pair)
    slope = (f1-f0)/(p1-p0)
    return f0-p0*slope, 1-f0-(1-p0)*slope


def run():
    here = Path(__file__).resolve().parent
    original = json.loads((here.parent / "2787" / "inputs.json").read_text(encoding="utf-8"))
    spec = json.loads((here / "inputs.json").read_text(encoding="utf-8"))
    gaps = spec["gaps"]
    beta = -math.log(original["low_reference_ratio"])/gaps[0]
    weights = [math.exp(-beta*e) for e in (0, gaps[0], sum(gaps))]
    b = [w/sum(weights) for w in weights]
    s = 1/(1+math.exp(beta*gaps[1]))
    lows = [original["preparations"][key] for key in spec["mixed_preparations"]]
    highs = [old_output(b, low, s) for low in lows]
    eps = spec["population_and_readout_error_each"]
    report = []
    for axis, preparations in enumerate((lows, highs)):
        outputs = [fresh_output(b, p, axis) for p in preparations]
        p0, p1 = sorted(preparations[:2])
        u, d = endpoints(list(zip(preparations[:2], outputs[:2])))
        assert abs(u - b[axis+1]) < 1e-13 and abs(d - b[axis]) < 1e-13
        assert abs((1-preparations[2])*u + preparations[2]*(1-d) - outputs[2]) < 1e-14
        eu = 2*eps*(p0+p1)/(p1-p0)
        ed = 2*eps*(2-p0-p1)/(p1-p0)
        for sign in product((-1, 1), repeat=4):
            probes = []
            for k in (0, 1):
                registered = preparations[k]
                actual = registered + eps*sign[k]
                registered_output = fresh_output(b, actual, axis) + eps*sign[2+k]
                probes.append((registered, registered_output))
            uu, dd = endpoints(probes)
            assert abs(uu-u) <= eu+1e-14 and abs(dd-d) <= ed+1e-14
        odds = u/d
        matched = 1/(1+math.exp(beta*gaps[axis]))
        limits = []
        for factor in spec["acceleration_factors"]:
            center = math.exp(-beta*gaps[axis]/factor)
            lo, hi = [center*(1+sgn*spec["relative_ratio_tolerance"]) for sgn in (-1, 1)]
            drifts = [(1-matched)*r-matched for r in (lo, hi)]
            limits.append([round(v, 10) for v in drifts])
        assert limits[0][1] < 0 < limits[-1][0]
        assert (u-eu)/(d+ed) < odds < (u+eu)/(d-ed)
        report.append({
            "gap": gaps[axis], "heldout": round(outputs[2], 12),
            "mixed_preparations": [round(v, 12) for v in preparations],
            "up_down_error_bounds": [round(eu, 12), round(ed, 12)],
            "drift_per_deexcitation": limits
        })
    # Mass loss from successive finite increments of rapidity for a null exhaust.
    log_mass = 4*math.pi/math.log(spec["tent_band_relative_factor"])
    for f in spec["acceleration_factors"]:
        proper_rate = 2*math.pi*f/(beta*spec["hbar"])
        half_duration = (beta/f)/math.log(spec["tent_band_relative_factor"])
        assert abs(2*half_duration*proper_rate-log_mass) < 1e-12  # hbar=1
        assert abs(math.log(math.exp(-2*half_duration*proper_rate/16)**16)+log_mass) < 1e-12
    return {"rows": report, "log_mass_ratio_lower_for_this_certificate": round(log_mass, 10)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = run()
    target = Path(__file__).with_name("independent_results.json")
    if args.write:
        target.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    if args.check and json.loads(target.read_text(encoding="utf-8")) != report:
        raise SystemExit("independent mixed-channel table differs")
    print(json.dumps(report, indent=2))
