"""Run the two reversible ladders and separate single-box and batch statistics."""

import argparse
import collections
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def routes(words, levels):
    menus = {}
    for label, word in words.items():
        tick = 0
        contacts = []
        for i, value in enumerate(word):
            for upper in range(value, 0, -1):
                jump = levels[upper] - levels[upper-1]
                contacts.append((i, upper, tick, jump))
                tick += jump
        menus[label] = contacts
    return menus


def play(word, menus, words, cap):
    actual = list(word)
    label = next((name for name in words if words[name] == word), None)
    work, peak, active = 0, 0, 0
    if label is None:
        return tuple(actual), work, peak, active

    def contact(instruction):
        nonlocal work, peak, active
        i, upper, base, step = instruction
        if base + step > cap:
            raise ValueError("full discharge/reload exceeds the material ladder")
        if (actual[i], work) == (upper, base):
            actual[i], work = upper - 1, base + step
        elif (actual[i], work) == (upper - 1, base + step):
            actual[i], work = upper, base
        else:
            raise AssertionError("unexpected active contact")
        active += 1
        peak = max(work, peak)

    for op in menus[label]:
        contact(op)
    assert not any(actual)
    label = "B" if label == "A" else "A"
    for op in reversed(menus[label]):
        contact(op)
    assert words[label] == tuple(actual)
    return tuple(actual), work, peak, active


def count_shells(n, levels):
    shells = collections.defaultdict(list)
    for high in range(n + 1):
        for mid in range(n - high + 1):
            shells[mid * levels[1] + high * levels[2]].append((n-mid-high, mid, high))
    return shells


def word_stats(prob):
    return float(prob[1]**13), float(prob[0]**8 * prob[2]**5)


def run():
    spec = read(HERE / "inputs.json")
    previous = read(HERE.parent / "2787" / "results.json")
    settings = read(HERE.parent / "2787" / "inputs.json")
    tick = settings["money_unit"]
    low = read(HERE.parent / "../archive_2777_2786/2782" / "inputs.json")["gap"]
    upper = read(HERE.parent / "../archive_2777_2786/2783" / "inputs.json")["rest_gap"]
    n = spec["copies"]
    levels = (0, round(low/tick), round((low+upper)/tick))
    words = {"A": (1,)*13, "B": (0,)*8 + (2,)*5}
    menus = routes(words, levels)
    cap = spec["work_capacity_ticks"]
    for first, second in (("A", "B"), ("B", "A")):
        out, work, peak, active = play(words[first], menus, words, cap)
        assert out == words[second] and (work, peak, active) == (0, 65, 23)
    control = (2, 0, 1, 1, 0, 0, 2, 0, 0, 0, 0, 0, 0)
    assert play(control, menus, words, cap) == (control, 0, 0, 0)
    try:
        play(words["A"], menus, words, cap-1)
    except ValueError:
        pass
    else:
        raise AssertionError("short work ladder accepted")
    assert all(max(map(len, count_shells(k, levels).values())) == 1 for k in range(1, n))
    shells = count_shells(n, levels)
    assert set(shells[65]) == {(0,13,0), (8,0,5)}

    # Load the same beta as the physical reference. Numerical records, as saved
    # in 2787, are rounded; use the generating ratio to avoid rounded exponents.
    beta = -math.log(settings["low_reference_ratio"]) / low
    thermal = np.exp(-beta*np.array(levels)*tick)
    thermal /= sum(thermal)
    counts = np.array(spec["correlated_shell_counts"])
    assert shells[int(counts @ levels)] == [tuple(counts)]
    weight = spec["gibbs_product_weight"]
    marginal = weight*thermal+(1-weight)*counts/n
    pa, pb = word_stats(thermal)
    ia, ib = word_stats(marginal)
    risk = spec["no_hit_risk"]
    assert abs(pa-pb) < 1e-20 and abs(ia-ib) > 1e-7
    assert abs(marginal[1]/marginal[0] - settings["low_reference_ratio"]) < 1e-12
    rest = (previous["thermal_assembly_rest_energy"] + (n-1)*spec["new_box_rest_energy"]
            + spec["work_slot_and_new_controls_initial_rest_energy"])
    p_prev = previous["thermal_assembly_E_p"]
    scale = rest / previous["thermal_assembly_rest_energy"]
    return {"round": 2788, "ticks": list(levels), "distinct_box_words": 3**n,
            "peak_work_ticks": cap, "work_ticks_returned_to": 0,
            "max_controlled_ladder_slots_with_idles": 2*sum(map(len, menus.values())),
            "active_contacts_per_swapped_word": 23,
            "thermal_p_A": pa, "thermal_p_B": pb,
            "thermal_batches_for_at_least_one_hit_95pc": math.ceil(math.log(risk)/math.log1p(-pa-pb)),
            "correlated_single": marginal.tolist(), "correlated_actual_p_A": weight*pa,
            "correlated_actual_p_B": weight*pb, "independent_same_marginal_p_A": ia,
            "independent_same_marginal_p_B": ib,
            "independent_same_marginal_signed_mean": ia-ib,
            "batches_chebyshev_half_effect_95pc_for_iid_nonthermal": math.ceil(
                4*(ia+ib)/(risk*(ia-ib)**2)),
            "initial_rest_energy_excluding_external_deployment": round(rest, 6),
            "initial_E_p_same_velocity_excluding_external_deployment": [round(x*scale, 6) for x in p_prev]}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    data = run()
    path = HERE / "results.json"
    if args.check:
        expected = read(path)
        for key, value in data.items():
            np.testing.assert_allclose(expected[key], value, rtol=1e-12, atol=1e-17)
    else:
        path.write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")
    print("2788 controllable comparisons, return and correlation countermodel checked")
