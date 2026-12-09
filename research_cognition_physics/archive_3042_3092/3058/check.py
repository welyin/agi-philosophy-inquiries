"""Steady exterior flow, signed logarithmic clock transfers, and orbit holdouts."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def mach_squared(y0, radius_ratio):
    """Solve y exp(-y) = y0 exp(-y0) / radius_ratio**4 on the subsonic branch."""
    if not 0 < y0 < 1 or radius_ratio < 1:
        raise ValueError("Require subsonic calibration and outward radius")
    if radius_ratio == 1:
        return y0
    target = math.log(y0) - y0 - 4 * math.log(radius_ratio)
    lo, hi = 0.0, y0
    for _ in range(100):
        mid = (lo + hi) / 2
        if math.log(mid) - mid < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def clock_ratio(values, conformal=False):
    # Log frequency transfers eliminate overall clock normalization.
    logs = [0.5 * math.log1p(-y) - (0.25 * y if conformal else 0.0) for y in values]
    return (logs[2] - logs[1]) / (logs[1] - logs[0])


def run():
    inp = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    c, day = inp["c_m_per_s"], inp["day_s"]
    by_name = {row[0]: row[1:] for row in inp["moons"]}
    r0_km, t0_days, _ = by_name[inp["calibration"]]
    v0 = 2 * math.pi * r0_km * 1000 / (day * t0_days)
    y0 = v0**2 / (2 * c**2 + v0**2)
    holdout = {}
    for name in inp["holdout"]:
        r_km, observed_days, eccentricity = by_name[name]
        ratio = r_km / r0_km
        y = mach_squared(y0, ratio)
        predicted = 2 * math.pi * r_km * 1000 / (c * day) * math.sqrt((1-y)/(2*y))
        assert predicted > 1.9 * observed_days
        holdout[name] = {
            "flow_period_days": predicted,
            "one_over_r_clock_potential_period_days": t0_days * ratio**1.5,
            "published_period_days": observed_days,
            "published_eccentricity": eccentricity,
            "period_ratio_flow_to_published": predicted / observed_days,
        }
    clocks = []
    for mu in inp["synthetic_mach_at_R"]:
        radii = inp["clock_radii_over_R"]
        ys = [mach_squared(mu**2, r) for r in radii]
        assert all(y < mu**2/r**4 for r,y in zip(radii[1:],ys[1:]))
        clocks.append({
            "mach_at_R": mu,
            "flat_ruler_log_transfer_ratio": clock_ratio(ys),
            "acoustic_conformal_at_same_material_stations": clock_ratio(ys, True),
            "inverse_radius_target_same_initial_deficit": clock_ratio([mu**2/r for r in radii]),
        })
    return {"calibration_mach_squared": y0, "period_holdouts": holdout, "three_clock_windows": clocks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = run()
    if parser.parse_args().check:
        expected = json.loads((HERE / "results.json").read_text(encoding="utf8"))
        for name, row in result["period_holdouts"].items():
            for field, value in row.items():
                assert math.isclose(value, expected["period_holdouts"][name][field], rel_tol=1e-12)
        for row, ref in zip(result["three_clock_windows"], expected["three_clock_windows"], strict=True):
            for field, value in row.items():
                assert math.isclose(value, ref[field], rel_tol=1e-12)
        assert math.isclose(result["calibration_mach_squared"], expected["calibration_mach_squared"], rel_tol=1e-12)
        assert result.keys() == expected.keys() and result["period_holdouts"].keys() == expected["period_holdouts"].keys()
        print("3058 radial flow predictions verified")
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
