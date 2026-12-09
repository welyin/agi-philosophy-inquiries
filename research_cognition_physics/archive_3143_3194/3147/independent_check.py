"""Independent compact-interface and time-resolved edge-charge checks for 3147."""

import argparse
import json
import math
from pathlib import Path


def rounded(value):
    return round(value, 10)


def charge_sector_audit():
    # Sector labels are (momentum, winding) on side 2, mapped to side 1.
    k1, k2 = 2, 3
    r1, r2 = 3, 2
    angle = math.atan2(k2 * r2, k1 * r1)
    index = k1 * k2
    representatives = [(n, w) for n in range(k1) for w in range(k2)]
    surviving = [(n, w) for n, w in representatives if n % k1 == w % k2 == 0]
    assert surviving == [(0, 0)]
    momenta_to_test = range(-3, 4)
    for n in momenta_to_test:
        for w in momenta_to_test:
            # Equality of n/R and wR suffices regardless of alpha-prime convention.
            assert (k1 * n) * r1 == (k2 * n) * r2
            assert (k2 * w) * r2 == (k1 * w) * r1
    return {
        "k1_k2": [k1, k2], "radii_1_2": [r1, r2],
        "oscillator_energy_transmission": rounded(math.sin(2 * angle) ** 2),
        "input_classes": len(representatives),
        "surviving_representatives": surviving,
        "formal_adjoint_product_eigenvalues": [0, index],
        "normalized_sector_filter_success_for_uniform_weights": rounded(len(surviving) / index),
    }


def edge_pulses():
    # Kamata et al.: first integrated peak calibrates the common entrance.
    r = 0.04
    return {
        "first_reflected_charge_over_input": r,
        "second_open_lead_echo_charge_over_input": rounded(-r * (1 - r * r)),
        "second_closed_end_echo_charge_over_input": rounded(1 - r * r),
        "ratio_closed_to_open_second_echo": rounded(-1 / r),
    }


def graphene_flight():
    u, v_measured = 1.7e6, 1.2e6
    r, dr = 0.48, 0.04
    def velocity(ratio):
        return u * (1 - ratio ** 2) / (1 + ratio ** 2)

    predicted = velocity(r)
    interval = [velocity(r + dr), velocity(r - dr)]
    r_from_flight = math.sqrt((u - v_measured) / (u + v_measured))
    # Travel-time slope for one traversal, not an absolute arrival time.
    return {
        "isolated_edge_speed_m_per_s": int(u),
        "amplitude_r_plusminus": [r, dr],
        "velocity_prediction_m_per_s": rounded(predicted),
        "amplitude_only_range_m_per_s": [rounded(v) for v in interval],
        "reported_coupled_speed_m_per_s": int(v_measured),
        "prediction_minus_reported_over_reported": rounded(predicted / v_measured - 1),
        "one_way_predicted_ps_per_um": rounded(1e6 / predicted),
        "one_way_reported_ps_per_um": rounded(1e6 / v_measured),
        "amplitude_ratio_implied_by_flight": rounded(r_from_flight),
        "reported_roundtrip_to_one_way_length_slope_ratio": 2,
        "reference_speed_needed_at_central_r_m_per_s": rounded(
            v_measured * (1 + r * r) / (1 - r * r)
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = {
        "round": 3147, "compact_topological_interface": charge_sector_audit(),
        "gaas_termination_holdout": edge_pulses(), "graphene_velocity_holdout": graphene_flight(),
    }
    rendered = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        if path.read_text(encoding="utf-8") != rendered:
            raise SystemExit("3147 independent result differs from reconstruction")
        print("3147 independent check passed")
    else:
        path.write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
