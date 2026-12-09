"""Post-publication holdouts for Brown et al., PRD 90, 094507 (2014).

Interval endpoints move each published component by one quoted width.
They carry no assigned joint probability. All dimensional entries are in MeV.
"""
import argparse
import json
from decimal import Decimal as D
from itertools import product
from pathlib import Path


OUT = Path(__file__).with_name("independent_results.json")


def measurement(center, symmetric, minus="0", plus="0"):
    c = D(center)
    half = sum(map(D, symmetric), D(0))
    return (c - half - D(minus), c, c + half + D(plus))


def compose(function, *triples):
    corners = [function(*args) for args in
               product(*[(lo, hi) for lo, _, hi in triples])]
    return min(corners), function(*(t[1] for t in triples)), max(corners)


def spin_dot(j):
    s, light = D(".5"), D(1)
    return (j * (j + 1) - s * (s + 1) - light * (light + 1)) / 2


def calculate():
    # Brown tables XVIII and XIX and the original LHCb papers.
    charm_qcd = measurement("3610", ["23", "22"])
    bottom_qcd = measurement("27", ["3.2", "8.6"])
    charm_pp = measurement("3621.40", [".72", ".27", ".14"])
    charm_p = measurement("3619.97", [".83", ".26"], "1.30", "1.90")
    bottom_low = measurement("3.653", [".018", ".006"])
    bottom_high = measurement("23.96", [".12", ".06"])
    center = compose(lambda x, y: (x+y)/2, charm_pp, charm_p)
    gap = compose(lambda x, y: x-y, bottom_high, bottom_low)
    diff = lambda x, y: x-y
    ratio = lambda x, y: x/y
    bottom_nuisance = compose(diff, gap, bottom_qcd)
    spin_low, spin_high = map(spin_dot, (D(".5"), D("1.5")))
    spin_slope = spin_high - spin_low
    assert 2*spin_low + 4*spin_high == 0
    assert center[1] == D("3620.685") and gap[1] == D("20.307")
    assert compose(diff, center, charm_qcd) == (
        D("-36.075"), D("10.685"), D("57.745"))
    assert bottom_nuisance == (D("-18.697"), D("-6.693"), D("5.311"))
    assert gap[0] > 0 and bottom_nuisance[0] < 0 < bottom_nuisance[2]

    triples = {
        "M_cc_isosymmetric_qcd": charm_qcd,
        "M_cc_pp_LHCb_2017": charm_pp,
        "M_cc_p_LHCb_2026_at_45_fs_plus_lifetime_scan": charm_p,
        "M_cc_observed_charge_center": center,
        "compatible_charm_center_offset_obs_minus_iso_qcd":
            compose(diff, center, charm_qcd),
        "bottom_spin_gap_qcd": bottom_qcd,
        "bottom_same_charge_threshold_gap_measured": gap,
        "compatible_bottom_gap_offset_1p5lambda_plus_delta_b": bottom_nuisance,
        "conditional_lambda_if_delta_b_zero":
            compose(lambda d: d/spin_slope, bottom_nuisance),
        "gap_over_cc_center_qcd": compose(ratio, bottom_qcd, charm_qcd),
        "gap_over_cc_center_observed": compose(ratio, gap, center),
    }
    return {
        "description": "Rounded endpoint arithmetic; all entries except ratios in MeV",
        "order": ["lower", "central", "upper"],
        "rows": {name: [float(round(v, 12)) for v in values]
                 for name, values in triples.items()},
        "spin_dot_eigenvalues_in_J_1over2_3over2": [float(spin_low), float(spin_high)],
        "sources": {
            "brown_tables_18_19": "https://arxiv.org/pdf/1409.0497",
            "lhcb_bottom_thresholds": "https://arxiv.org/abs/1411.4849",
            "lhcb_cc_pp": "https://doi.org/10.1103/PhysRevLett.119.112001",
            "lhcb_cc_p": "https://doi.org/10.1103/dmv6-7gdv",
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    if args.write:
        OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                       encoding="utf-8")
    elif json.loads(OUT.read_text(encoding="utf-8")) != result:
        raise SystemExit("Stored Brown/LHCb results differ")
    else:
        print("3019 independent check OK")
