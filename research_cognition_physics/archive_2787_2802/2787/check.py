"""Enumerate complete two-contact transactions in the same moving capture."""

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(folder, name="inputs.json"):
    return json.loads((HERE.parent / folder / name).read_text(encoding="utf-8"))


def contacts(r, i, j):
    if (r, i) == (0, 1):
        r, i = 1, 0
    elif (r, i) == (1, 0):
        r, i = 0, 1
    middle = r
    if (r, j) == (1, 1):
        r, j = 2, 0
    elif (r, j) == (2, 0):
        r, j = 1, 1
    return middle, (r, i, j)


def table(p, g, h, quantum, reserve, beta, gamma, v, c, primary_rest, module_rest):
    levels = (0, g, g + h)
    b = np.exp(-beta * np.array(levels))
    b /= b.sum()
    s = 1 / (1 + math.exp(beta * h))
    b_mid = np.zeros(3)
    joint = np.zeros((3, 3))
    used = set()
    final_words = set()
    cold_and_selected = 0.
    final_excitation = 0.
    for r, i, j in itertools.product(range(3), range(2), range(2)):
        prob = b[r] * (p if i else 1-p) * (s if j else 1-s)
        mid, word = contacts(r, i, j)
        z, u, w = word
        energy = levels[r] + g*i + h*j
        tick = reserve - round(energy / quantum)
        assert 0 <= tick <= reserve
        assert math.isclose(quantum*tick + energy, reserve*quantum)
        comp = round(h/quantum) * (1-j)
        core = reserve - round(h/quantum) - round((levels[r]+g*i)/quantum)
        assert tick == core + comp and 0 <= core <= reserve - round(h/quantum)
        transfer = h * (w-j)
        rest_main = primary_rest + (levels[z]+g*u) - (levels[r]+g*i)
        rest_mod = module_rest + transfer
        assert math.isclose(rest_main + rest_mod, primary_rest + module_rest)
        for scale in [gamma, gamma*v/c**2]:
            assert math.isclose((rest_main + rest_mod)*scale, (primary_rest+module_rest)*scale)
        assert math.isclose(levels[z] + g*u + h*w, energy, abs_tol=1e-13)
        assert math.isclose(levels[mid] + g*u, levels[r] + g*i, abs_tol=1e-13)
        used.add(tick)
        final_words.add(word)
        b_mid[mid] += prob
        joint[(u-i)+1, (w-j)+1] += prob
        final_excitation += prob*w
        if u-i == -1 and w == 0:
            cold_and_selected += prob
    assert len(final_words) == 12
    assert math.isclose(joint.sum(), 1)
    signs = np.array([-1, 0, 1])
    q1 = g * (joint.sum(axis=1) @ signs)
    q2 = h * (joint.sum(axis=0) @ signs)
    assert abs(q1 - g*(b[1]-p*(b[0]+b[1]))) < 1e-12
    assert abs(q2 - h*s/g*q1) < 1e-12
    assert np.allclose(joint[2] / joint[2].sum(), [0, 1, 0])
    assert np.allclose(joint[0] / joint[0].sum(), [s, 1-s, 0])
    assert math.isclose(cold_and_selected, p*b[0])
    assert math.isclose(final_excitation, b[2] + s*(1-p)*(1-b[2]))
    return {
        "low_probe_excited": p, "high_probe_excited": s, "R_initial": b.tolist(),
        "R_after_first": b_mid.tolist(), "Q_low": q1, "Q_high": q2,
        "high_gap_inverse_slope_after_first": math.log(b_mid[1]/b_mid[2])/h,
        "source_reserve_used_tick_labels": sorted(used), "joint_low_by_high": joint.tolist(),
        "unconditional_upper_excitation": final_excitation,
        "low_release_and_upper_ground_probability": cold_and_selected,
        "upper_probe_lab_delta_energy": gamma*q2, "upper_probe_lab_delta_momentum": gamma*v*q2/c**2
    }


def run():
    spec = read("2787")
    cargo = read("../archive_2777_2786/2781")
    old = next(row for row in read("../archive_2777_2786/2781", "results.json")["trials"]
               if row["trial"] == spec["capture_trial"])
    c = cargo["null_speed"]
    target_energy = old["cargo_energy_after"] + cargo["receiver_rest_energy"]
    p_target = old["momentum_after"]
    mu = math.sqrt(target_energy**2 - (c*p_target)**2)
    v, gamma = c**2 * p_target/target_energy, target_energy/mu
    module = read("../archive_2777_2786/2783")
    h = module["rest_gap"]
    module_rest = module["accessory_one_excitation_rest_energy"]
    g = read("../archive_2777_2786/2782")["gap"]
    assert g == spec["low_gap"]
    beta = -math.log(spec["low_reference_ratio"])/g
    dur = read("../archive_2777_2786/2786")["window_proper_time"]
    cases = {name: table(p, g, h, spec["money_unit"], spec["reserve_ticks"], beta,
                         gamma, v, c, mu, module_rest) for name, p in spec["preparations"].items()}
    assert abs(cases["matched"]["Q_high"]) < 1e-12
    assert cases["inverted_low"]["Q_high"] < cases["positive_temperature_hot"]["Q_high"] < 0 < cases["cold_low"]["Q_high"]
    def rounded(obj):
        if isinstance(obj, dict):
            return {k: rounded(v0) for k, v0 in obj.items()}
        if isinstance(obj, list):
            return [rounded(v0) for v0 in obj]
        return round(float(obj), 10) if isinstance(obj, (float, np.floating)) else obj
    return rounded({"round": 2787, "calibration_beta": beta,
                    "capture_four_momentum_E_p": [target_energy, p_target],
                    "capture_rest_energy": mu, "comoving_velocity": v,
                    "thermal_assembly_rest_energy": mu + module_rest,
                    "thermal_assembly_E_p": [(mu+module_rest)*gamma, (mu+module_rest)*gamma*v/c**2],
                    "total_lab_contact_duration": 2*gamma*dur,
                    "fresh_upper_repeat_Q": 0.0, "cases": cases})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    path = HERE / "results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != result:
            raise SystemExit("2787 data differ")
    else:
        path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print("2787 complete moving-target heat transactions checked")
