"""Two-gap thermometry using finite incoming preparations and independently paid motion."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def contact_output(excited, reference, lower):
    """Enumerate the actual resonant exchange on a fresh three-level reference."""
    occupations = (1 - excited, excited)
    total = 0.0
    for r, weight in enumerate(reference):
        for bit, probability in enumerate(occupations):
            final = bit
            if (r, bit) == (lower, 1):
                final = 0
            if (r, bit) == (lower + 1, 0):
                final = 1
            total += weight * probability * final
    return total


def evaluate():
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    thermal = json.loads((HERE / cfg["thermal_runs"]).read_text(encoding="utf8"))
    motion = json.loads((HERE / cfg["kinematics"]).read_text(encoding="utf8"))
    cases = [thermal["cases"][name] for name in cfg["mixed_preparations"]]
    ref = cases[0]["R_initial"]
    beta = math.log(2) / cfg["gaps"][0]
    c = motion["c0"]
    error = cfg["population_and_readout_error_each"]
    rows = []
    for idx, gap in enumerate(cfg["gaps"]):
        if idx == 0:
            pop = [case["low_probe_excited"] for case in cases]
        else:
            pop = [case["high_probe_excited"] + case["Q_high"] / gap for case in cases]
        pairs = sorted((p, contact_output(p, ref, idx)) for p in pop[:2])
        (p0, f0), (p1, f1) = pairs
        slope = (f1 - f0) / (p1 - p0)
        up = f0 - slope * p0
        down = 1 - slope - up
        predicted = up + slope * pop[2]
        assert abs(predicted - contact_output(pop[2], ref, idx)) < 1e-12
        assert abs(up / down - math.exp(-beta * gap)) < 1e-8
        e_up = 2 * error * (p0 + p1) / (p1 - p0)
        e_down = 2 * error * (2 - p0 - p1) / (p1 - p0)
        assert min(up - e_up, down - e_down) > 0
        band = [(up - e_up) / (down + e_down), (up + e_up) / (down - e_down)]
        atlas = []
        for factor in cfg["acceleration_factors"]:
            acceleration = factor * (2 * math.pi * c) / (cfg["hbar"] * beta)
            odds = math.exp(-beta * gap / factor)
            delta = cfg["relative_ratio_tolerance"]
            allowed = [odds * (1 - delta), odds * (1 + delta)]
            if factor < 1:
                assert allowed[1] < band[0]
            if factor > 1:
                assert band[1] < allowed[0]
            matched = 1 / (1 + math.exp(beta * gap))
            drift = [(1 - matched) * ratio - matched for ratio in allowed]
            atlas.append({"factor": factor, "proper_acceleration": acceleration,
                          "conditional_ratio_interval": allowed, "drift_over_deexcitation": drift})
        rows.append({"gap": gap, "preparations": pop, "estimated_up_down": [up, down],
                     "fresh_reference_ratio_band": band, "heldout_output": predicted,
                     "conditional_boost_readings": atlas})
    log_fuel_ratio = 4 * math.pi / math.log(cfg["tent_band_relative_factor"])
    return {"round": 2790, "calibrated_beta": beta, "rows": rows,
            "minimum_log_mass_ratio_for_chosen_band_guard": log_fuel_ratio,
            "log10_mass_ratio": log_fuel_ratio / math.log(10)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    record = evaluate()
    target = HERE / "results.json"
    if parser.parse_args().write:
        target.write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
    else:
        assert record == json.loads(target.read_text(encoding="utf8"))
    print("2790: two calibrated mixed probes, two held-out outputs, three acceleration settings")
