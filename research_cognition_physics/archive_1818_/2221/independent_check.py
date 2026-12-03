"""Recompute Dewey's two separate sulfur runs and a conditional path-record bound."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = "https://arxiv.org/pdf/nucl-ex/0507011"
# Table VI. Picometres, statistical widths only; counts are Bragg angle measurements.
LINES = (
    (841,  1.47429306, .00000014, 26, 1.47429225, .00000012, 25),
    (2380, .52103852,  .00000030, 18,  .52103905, .00000023, 31),
    (5421, .228730970, .000000063, 42, .22873089, .00000013, 30),
)


def rounded(value, digits=10):
    return round(value, digits)


def stretch_and_holdout():
    changes = []
    boxes = []
    for _, old, u, _, new, v, _ in LINES:
        changes.append(1e6 * math.log(new / old))
        boxes.append((1e6 * math.log((new - v)/(old + u)),
                      1e6 * math.log((new + v)/(old - u))))
    _, old0, u0, _, new0, v0, _ = LINES[0]
    result = {}
    for index in (1, 2):
        label, old, u, _, new, v, _ = LINES[index]
        residual = changes[index] - changes[0]
        box = [boxes[index][0] - boxes[0][1], boxes[index][1] - boxes[0][0]]
        # Independent check in the four-dimensional rectangle, before linearization.
        corners = [1e6 * math.log((new + a*v)/(new0 + b*v0) *
                                  (old0 + c*u0)/(old + d*u))
                   for a, b, c, d in itertools.product((-1, 1), repeat=4)]
        assert abs(box[0]-min(corners)) < 1e-8 and abs(box[1]-max(corners)) < 1e-8
        sigma_ind = 1e6 * math.hypot(u/old, v/new, u0/old0, v0/new0)
        result[str(label)] = {
            "predicted_1999_pm_using_841_only": rounded(old*new0/old0, 12),
            "observed_1999_pm": new,
            "log_double_ratio_ppm": rounded(residual, 7),
            "one_reported_statistical_width_rectangle_ppm": [rounded(x, 7) for x in box],
            "linear_stat_width_ppm_if_independent": rounded(sigma_ind, 7),
        }
    minimax = max(0, max(l for l, r in boxes)-min(r for l, r in boxes))/2
    assert result['2380']['one_reported_statistical_width_rectangle_ppm'][0] > 0
    assert result['5421']['one_reported_statistical_width_rectangle_ppm'][0] < 0
    assert abs(minimax - .18653013) < 1e-7
    return {"source_tables_II_and_VI": SOURCE, "training_line_keV": 841,
            "source_mass_g_1998_single_1999_poly_ZnS": [8.1, 16.8],
            "lines_quoted_keV_pm_one_width_angle_count_each_period": LINES,
            "held_out": result,
            "minimum_uniform_line_dependent_log_change_after_fitting_any_common_scale_ppm": {
                "using_printed_central_values": rounded((max(changes)-min(changes))/2, 7),
                "allowing_all_six_one_width_stat_boxes": rounded(minimax, 7)}}


def path_check():
    # Table VII, measured photon energies, without adding recoil energy to a photon.
    si, s = [3538966.3, 4933946.3], [840974.08, 2379557.6, 5420525.5]
    margin = (max(s)-max(si))/2
    # A stored classical binary flag, equal prior branch amplitudes, inaccessible copy.
    examples = []
    for false, true in ((0., 1.), (0., .90), (.01, .90)):
        tag0 = (math.sqrt(1-false), math.sqrt(false))
        tag1 = (math.sqrt(1-true), math.sqrt(true))
        overlap = sum(a*b for a, b in zip(tag0, tag1))
        # Positive conditional amplitudes attain this bound, if the released flag is the sole tag.
        bell = sum((a+b)**2 for a,b in zip(tag0, tag1))/4
        assert math.isclose(bell,(1+overlap)/2)
        examples.append({"click_given_Si": false, "click_given_S": true,
                         "maximum_visibility_from_this_tag_alone": rounded(overlap),
                         "maximum_unselected_Bell_return_from_this_tag_alone": rounded(bell)})
    assert margin > 243000 and len(si) != len(s)
    return {"table_VII_measured_photon_energies_eV_Si_then_S": [si,s],
            "threshold_midpoint_eV": rounded((max(s)+max(si))/2, 2),
            "margin_each_side_from_measured_centres_eV": rounded(margin,2),
            "half_gap_worst_case_one_reported_centre_width_eV": rounded(margin-(4.+2.3)/2,2),
            "assumed_detector_examples_not_measurements": examples}


def calculate():
    return {"sulfur_cross_run": stretch_and_holdout(), "selected_cascades": path_check()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    payload = json.dumps(calculate(), indent=2, sort_keys=True)
    if args.check:
        assert json.loads(payload) == json.loads((HERE/'independent_results.json').read_text(encoding='utf-8-sig'))
        print('2221 two sulfur samples, line-ratio holdouts and radiation tag PASS',
              hashlib.sha256(payload.encode()).hexdigest()[:12])
    else:
        print(payload)
