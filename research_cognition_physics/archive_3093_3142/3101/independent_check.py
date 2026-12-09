"""Soft gauge test on the two four-photon events of SLAC-PUB-4004, Table 5."""

import argparse
import cmath
import json
import math
from pathlib import Path


# Rows are (azimuth degrees, polar angle degrees, energy GeV).
EVENTS = {
    "6084-8012": {
        "measured": [(79.2, 139.9, 12.2), (243.4, 74.0, 9.4),
                     (16.8, 36.6, 6.8), (174.1, 88.0, 0.9)],
        "fit": [(79.2, 138.3, 11.2), (243.4, 73.2, 10.1),
                (16.8, 36.3, 6.8), (174.1, 88.0, 0.9)],
    },
    "6728-4951": {
        "measured": [(29.2, 51.9, 14.0), (222.9, 135.9, 9.0),
                     (223.2, 157.4, 5.0), (187.9, 91.2, 3.7)],
        "fit": [(29.3, 52.4, 13.7), (222.9, 136.4, 8.9),
                (223.2, 157.4, 1.9), (187.8, 91.3, 4.4)],
    },
}
OUT = Path(__file__).with_name("independent_results.json")


def evaluate(rows):
    transverse = [energy * math.sin(math.radians(theta)) *
                  cmath.exp(1j * math.radians(phi)) for phi, theta, energy in rows]
    leading = max(map(abs, transverse))
    unit_vectors = [p / leading for p in transverse]
    ratio = sum(abs(p) ** 2 for p in unit_vectors) - 1
    bound = 1 - ratio
    tolerance = max(0, (1 - math.sqrt(ratio)) / (1 + math.sqrt(ratio)))
    amplitudes = [abs(sum(p ** n for p in unit_vectors)) for n in range(1, 9)]
    assert min(amplitudes[1:]) >= bound - 1e-12
    return {
        "pt_GeV": [round(abs(p), 6) for p in transverse],
        "closure_transverse_GeV_from_printed_values": round(abs(sum(transverse)), 6),
        "sum_others_squared_over_largest_squared": round(ratio, 7),
        "uniform_all_rank_reverse_triangle_lower_bound_if_positive": round(bound, 7),
        "symmetric_relative_pt_error_threshold_if_positive": round(tolerance, 7),
        "unseen_photon_scalar_transverse_sum_GeV_threshold_at_fixed_four_reads":
            round(leading * math.sqrt(max(bound, 0)), 6),
        "abs_complex_sum_over_ptmax_to_power_n_for_n_1_through_8":
            [round(v, 7) for v in amplitudes],
    }


def results():
    cases = {event: {kind: evaluate(rows) for kind, rows in record.items()}
             for event, record in EVENTS.items()}
    robust_event = cases["6728-4951"]
    for case in robust_event.values():
        assert case["uniform_all_rank_reverse_triangle_lower_bound_if_positive"] > 0.4
    assert cases["6084-8012"]["fit"]["closure_transverse_GeV_from_printed_values"] < 0.15
    assert robust_event["fit"]["closure_transverse_GeV_from_printed_values"] < 0.15
    return {
        "source": "SLAC-PUB-4004, Table 5, 29 GeV electron-positron collisions",
        "events": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    computed = results()
    if args.check:
        if computed != json.loads(OUT.read_text(encoding="utf-8")):
            raise SystemExit("3101 independent output mismatch")
        print("3101 independent checks passed")
    else:
        OUT.write_text(json.dumps(computed, indent=2) + "\n", encoding="utf-8")
