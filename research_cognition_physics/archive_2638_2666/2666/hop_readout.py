"""Paid local exchange spectroscopy on the held-out loaded link of round 2666."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("loaded_layers_2666", HERE / "check.py")
model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model)


def finite(value):
    return float(format(value, ".8g"))


def onsite_difference(energy, left, right, gain):
    speed_squared = 1 - 1 / energy ** 2

    def log_ratio(phi):
        a = gain * phi
        return -0.75 * a + 0.5 * math.log1p(speed_squared * math.expm1(-a))

    left_log = log_ratio(left)
    return energy * math.exp(left_log) * math.expm1(log_ratio(right) - left_log)


def link_sample(sign, stiffness):
    held_pressure = sign * model.profile(model.P["mode"])
    held_traffic = sign * model.profile(model.P["other_mode"])
    zero = np.zeros(model.N, dtype=int)
    phi = model.run_load(stiffness, zero, held_traffic, held_pressure)[4]
    ticks = np.zeros(model.N, dtype=int)
    bins = list(np.rint(model.EA / model.QUANTUM).astype(int)) * 4
    model.pay_transfer(held_traffic, bins, ticks, stiffness)
    link = model.GAIN * model.QUANTUM * ticks[0]
    left, right = phi[0:2]
    return float(left), float(right), float(link)


def conf_gap(energy, background, stiffness):
    left, right, link = background
    a = model.GAIN * energy
    gradient = left - right
    bare = onsite_difference(energy, left, right, model.GAIN)
    self_energy = (1 + stiffness) * a * a / 2
    load_shift = a * (stiffness * gradient - (1 + stiffness) * link)

    def stored(j):
        return j ** 2 / 2 + stiffness * (gradient - j) ** 2 / 2

    assert abs((stored(link - a) - stored(link)) - (self_energy + load_shift)) < 1.e-16
    linear_bare = model.GAIN * (0.75 * energy + (energy ** 2 - 1) / (2 * energy)) * gradient
    return {"full": bare + self_energy + load_shift, "bare": bare, "linear_bare": linear_bare,
            "store": load_shift, "self": self_energy}


def evaluate():
    stiffness = 64
    rest = 1.0
    moving = float(model.EB[0])
    assert energy_bin_valid(rest) and energy_bin_valid(moving)
    cases = [link_sample(sign, stiffness) for sign in (1, -1, 0)]
    assert max(abs(a + b) for a, b in zip(cases[0], cases[1])) < 1.e-12
    cold = [conf_gap(rest, case, stiffness) for case in cases]
    hot = [conf_gap(moving, case, stiffness) for case in cases]
    assert min(item["full"] for item in cold + hot) > 0
    rest_odd = (cold[0]["full"] - cold[1]["full"]) / 2
    pressure = (moving ** 2 - 1) / (2 * moving)
    ratio = (0.75 * moving + pressure) / (0.75 * rest)
    one_potential = hot[2]["full"] + ratio * rest_odd
    full = hot[0]["full"]
    bare_with_self = hot[2]["full"] + hot[0]["bare"]
    discrepancy = min(abs(full - one_potential), abs(full - bare_with_self))
    assert discrepancy > 1.e-9
    g = discrepancy / 16
    duration = math.pi / (2 * g)
    # Unitless pulse-area/calibration limits for one addressed transition.
    drift = 0.04 * g
    area_error = 0.01
    unitary_error = area_error + drift * duration / 2
    success = 1 - unitary_error ** 2
    off_upper = min(1., (2 * g / math.hypot(discrepancy, 2 * g) + unitary_error) ** 2)
    # Safe per-site |delta phi| for one fourth of the detuning budget;
    # in |gain*phi|<=0.01 each single-particle derivative is <=1.3*gain*E.
    max_phi_error = drift / (4 * 2 * model.GAIN * moving * (stiffness + 1.3))
    assert model.GAIN * max(abs(cases[0][0]), abs(cases[0][1])) < .01
    nonlinear = max(abs(item["bare"] - item["linear_bare"]) for item in cold + hot)
    assert nonlinear < g * .01
    endpoints = [[finite(x) for x in case] for case in cases]
    formatted_gaps = [{k: finite(v) for k, v in trial.items()} for trial in hot]
    return {"K":stiffness, "edge":[0,1], "gain":model.GAIN,
            "source_plus_minus_blank_phi_left_right_flux":endpoints,
            "actual_energy_bins":[int(round(e/model.QUANTUM)) for e in [rest, moving]],
            "moving_pressure_weight":finite(pressure),"single_gear_held_out_ratio":finite(ratio),
            "rest_plus_minus_blank_total_gaps":[finite(item["full"]) for item in cold],
            "moving_plus_minus_blank":formatted_gaps,
            "held_out_full_bare_plus_blank_one_gear_plus_blank":
                [finite(x) for x in (full,bare_with_self,one_potential)],
            "minimum_competing_detuning":finite(discrepancy),"rabi_coupling":finite(g),
            "pi_time":finite(duration),"detuning_budget":finite(drift),
            "safe_per_site_meter_drift":finite(max_phi_error),
            "largest_onsite_nonlinear_correction":finite(nonlinear),
            "conservative_target_probability_lower":finite(success),
            "conservative_competitor_probability_upper":finite(off_upper),
            "minimum_all_shot_gap_with_loss_at_most_0p05":finite(success - .05 - off_upper)}


def energy_bin_valid(energy):
    ticks = energy / model.QUANTUM
    return abs(ticks - round(ticks)) < 1.e-12 and 0 <= ticks < model.P["register_size"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--write", action="store_true")
    flags.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = HERE / "hop_readout_results.json"
    result = evaluate()
    if args.write:
        with out.open("x", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(result,ensure_ascii=False,indent=2) + "\n")
    if json.loads(out.read_text(encoding="utf-8")) != result:
        raise SystemExit("2666 hop spectrum differs")
    print("2666 hop", hashlib.sha256(out.read_bytes()).hexdigest()[:12])


if __name__ == "__main__":
    main()
