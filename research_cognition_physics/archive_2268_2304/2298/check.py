"""Frozen pointwise cross-experiment test of two independently specified proton shapes."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def shape(x, mass):
    return (1 + x/mass**2)**-4


def common_scale(points, profile):
    """Minimax multiple of reported point errors needed for one free normalization."""
    items = [(y/profile(x), err/profile(x)) for x, y, err in points]
    width = max((a-b)/(ra+rb) for a, ra in items for b, rb in items)
    lo = max(a-width*ra for a, ra in items)
    hi = min(a+width*ra for a, ra in items)
    assert abs(lo-hi) < 1e-9 and lo > 0
    return width


def ratio_box(first, last, widths=1):
    _, y0, e0 = first
    _, y1, e1 = last
    assert y0 > widths*e0
    return [max(0, y1-widths*e1)/(y0+widths*e0), (y1+widths*e1)/(y0-widths*e0)]


def jensen_bin(row, mass):
    l, h, x = row[:3]
    f = lambda a: shape(a, mass)
    return f(x), ((h-x)*f(l)+(x-l)*f(h))/(h-l)


def rounded(obj):
    if isinstance(obj, float):
        return round(obj, 10)
    if isinstance(obj, list):
        return [rounded(v) for v in obj]
    if isinstance(obj, dict):
        return {k: rounded(v) for k, v in obj.items()}
    return obj


def run():
    data = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    train = [(r[5], r[6], r[-1]) for r in data["hall_c"]["rows"]]
    def measured(name):
        return [(r[2], r[4], math.hypot(*r[-2:])) for r in data[name]["rows"]]
    blind, third = measured("gluex"), measured("clas12")
    assert [len(train), len(blind), len(third)] == [6, 4, 6]
    assert max(x for sample in [train, blind, third] for x, _, _ in sample) <= data["xmax"]
    assert data["gluex"]["rows"][-1][3] == data["gluex"]["rows"][-2][3]
    same_energy = blind[-2:]
    first, last = blind[0], blind[-1]
    out = {}
    rates = []
    for label, (_, _, mass, mass_error) in data["lattice"]["dipoles"].items():
        f = lambda x: shape(x, mass)
        scale = sum(f(x)*y/e**2 for x, y, e in train)/sum((f(x)/e)**2 for x, _, e in train)
        raw = [scale*f(x) for x, _, _ in blind]
        ratio = f(last[0])/f(first[0])
        rates.append(ratio)
        low, high = [jensen_bin(r, mass) for r in (data["gluex"]["rows"][0], data["gluex"]["rows"][-1])]
        out[label] = {
            "hall_c_only_scale_nb_per_GeV2": scale,
            "gluex_predictions_at_its_four_means_same_normalization": raw,
            "free_scale_minimax_width_hall_c_gluex_clas12":
                [common_scale(s, f) for s in (train, blind, third)],
            "gluex_outer_ratio": ratio,
            "gluex_outer_ratio_over_printed_lambda_width":
                [shape(last[0], m)/shape(first[0], m) for m in (mass-mass_error, mass+mass_error)],
            "raw_bin_extremal_ratio_given_true_weighted_means":
                [high[0]/low[1], high[1]/low[0]]
        }
    flat = lambda x: 1
    aspect = max(rates)/min(rates)
    # A single smooth reciprocal amplitude factor attains equality on every x.
    x0, x1 = first[0], last[0]
    mg, mq = [data["lattice"]["dipoles"][k][2] for k in ("g", "uds")]
    def amp_ratio(x):
        return math.sqrt(shape(x, mg)/shape(x, mq))
    norm = math.sqrt(amp_ratio(x0)*amp_ratio(x1))
    for x in (x0, .87, 1.21, x1):
        comp = amp_ratio(x)/norm
        assert 1/aspect**.25-1e-12 <= comp <= aspect**.25+1e-12
        assert math.isclose(shape(x, mg), norm**2*comp**2*shape(x, mq))
    equal_e_diff = same_energy[0][1]-same_energy[1][1]
    floor = equal_e_diff-2*sum(e for _, _, e in same_energy)
    assert floor > 0 and common_scale(same_energy, flat) > 2
    return rounded({
        "profiles": out,
        "gluex_outer_observed_ratio": last[1]/first[1],
        "outer_ratio_1_point_width_box": ratio_box(first, last),
        "relative_absolute_scale_box_if_two_scale_errors_bounded":
            [(1-.195)/(1+.04), (1+.195)/(1-.04)],
        "flat_minimax_width_hall_c_gluex_clas12": [common_scale(s, flat) for s in (train, blind, third)],
        "gluex_same_printed_9p83_GeV":
            {"flat_minimax_width": common_scale(same_energy, flat),
             "minimum_cross_section_drop_at_two_point_widths_nb_per_GeV2": floor},
        "source_amplitude_matching": {
            "outer_shape_ratio_separation_factor": aspect,
            "sharp_multiplicative_limit_one_shape_adjustable": aspect**.25,
            "sharp_common_limit_both_shapes_adjustable": aspect**.125
        },
        "scope": "retrospective transfer using point estimates; per-point boxes are not confidence regions"
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = (json.dumps(run(), indent=2)+"\n").encode()
    path = HERE/"results.json"
    if args.check:
        if path.read_bytes() != payload:
            raise SystemExit("results.json differs")
    else:
        path.write_bytes(payload)
    print(sha256(payload).hexdigest()[:12])
