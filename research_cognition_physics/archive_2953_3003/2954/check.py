"""Reproduce the published-data and conditional energy checks in round 2954."""
import argparse
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def interval(pair, widths):
    center, error = pair
    return [center - widths * error, center + widths * error]


def angles(c_out, v_out, c_in, v_in):
    # The outside x coordinate decreases, the inside x' coordinate increases.
    partner = math.degrees(math.atan2(v_in - c_in, v_out - c_out))
    co = math.degrees(math.atan2(v_in + c_in, v_out - c_out))
    return partner, co, partner - co


def integrate(fun, lower, upper, intervals=256):
    step = (upper - lower) / intervals
    values = [fun(lower + step * i) for i in range(intervals + 1)]
    return step * (values[0] + values[-1] + 4 * sum(values[1:-1:2])
                   + 2 * sum(values[2:-1:2])) / 3


def compute(data):
    d = data["data"]
    s = data["new_conditional_protocol"]
    h, kb = s["planck_J_s"], s["boltzmann_J_K"]
    base, target = d["gradient_temperature_units_mcout2"], d["partner_spectrum_area_temperature_units_mcout2"]
    velocities = [d["driven_speeds_mm_s"][name] for name in ("c_out", "v_out", "c_in", "v_in")]
    sound_angles = angles(*(v[0] for v in velocities))
    by_width = {}
    for widths in data["assessment"]["width_multipliers"]:
        pred_box, obs_box = interval(base, widths), interval(target, widths)
        ratio = [obs_box[0] / pred_box[1], obs_box[1] / pred_box[0]]
        # Separation rises with U=c_out-v_out and c_in, declines with v_in
        # throughout all boxes. The 16 shared-parameter corners include the extrema.
        ends = itertools.product(*(interval(v, widths) for v in velocities))
        gaps = [angles(*vs)[2] for vs in ends]
        largest_offset = sum([d["unsigned_angle_offset_deg"][0],
                              widths * d["unsigned_angle_offset_deg"][1]])
        by_width[str(widths)] = {
            "spectral_to_gradient_ratio_box": ratio,
            "fixed_temperature_multiples_inside": [c for c in data["assessment"]["fixed_temperature_multiples"]
                                                   if ratio[0] <= c <= ratio[1]],
            "driven_two_branch_angle_separation_deg": [min(gaps), max(gaps)],
            "minimum_spontaneous_to_exact_copropagating_angle_deg": max(0, min(gaps) - largest_offset),
        }

    temp = d["gradient_temperature_nK"][0]
    f = s["test_frequency_Hz"]
    lo, hi = s["ordinary_Hz_passband"]
    extra = s["outgoing_thermal_displacement_variance_per_mode"]

    def n(nk, hz):
        return 1 / math.expm1(h * hz / (kb * nk * 1e-9))

    def flux(nk, bins):
        return integrate(lambda hz: h * hz * n(nk, hz), lo, hi, bins)

    b2 = n(temp, f)
    alpha, beta = math.sqrt(1 + b2), math.sqrt(b2)
    # Four phases reproduce the added circular-noise second moments exactly.
    output_second = []
    for ph in (1, 1j, -1, -1j):
        z = math.sqrt(extra) * ph
        ip, im = alpha * z, -beta * z.conjugate()
        oh, op = alpha * ip + beta * im.conjugate(), alpha * im + beta * ip.conjugate()
        output_second.append((abs(oh)**2, abs(op)**2, (oh * op).real, abs(ip)**2 - abs(im)**2))
    moments = [sum(samples) / len(samples) for samples in zip(*output_second)]
    geom_box = interval(d["gradient_temperature_nK"], 1)
    freq_temperature = kb * temp * 1e-9 / h
    added_power = extra * h * (hi**2 - lo**2) / 2
    result = {
        "dimensionless_temperature_ratio": target[0] / base[0],
        "ordinary_thermal_frequency_Hz": freq_temperature,
        "surface_gravity_gradient_per_s": 4 * math.pi**2 * freq_temperature,
        "central_angles_deg_partner_and_coprop": list(sound_angles[:2]),
        "rectangular_sensitivity": by_width,
        "outgoing_port_conditional_no_calorimetry_in_paper": {
            "nH_baseline_new": [b2, b2 + extra],
            "pair_abs_squared_baseline_new": [b2 * (1 + b2), b2 * (1 + b2)],
            "changes_in_output_H_P_pair_and_signed_input_occupation": moments,
            "up_down_rate_ratios": [b2 / (1 + b2), (b2 + extra) / (1 + b2 + extra)],
            "ideal_band_power_W": flux(temp, 512),
            "one_published_width_band_power_W": [flux(t, 512) for t in geom_box],
            "quadrature_repeat_difference_W": abs(flux(temp, 256) - flux(temp, 512)),
            "extra_supplied_power_W": added_power,
            "band_power_driven_state_W": flux(temp, 512) + added_power,
        },
    }
    assert math.isclose(moments[0], extra) and math.isclose(moments[3], extra)
    assert abs(moments[1]) < 1e-25 and abs(moments[2]) < 1e-14
    assert by_width["3"]["fixed_temperature_multiples_inside"] == [1]
    assert by_width["2"]["minimum_spontaneous_to_exact_copropagating_angle_deg"] > 0
    assert result["outgoing_port_conditional_no_calorimetry_in_paper"]["quadrature_repeat_difference_W"] < 1e-42
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    inputs = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    output = json.dumps(compute(inputs), indent=2, ensure_ascii=False) + "\n"
    dest = HERE / "results.json"
    if args.write:
        dest.write_text(output, encoding="utf-8")
    else:
        assert json.loads(dest.read_text(encoding="utf-8")) == json.loads(output)
        print("2954: held-out acoustic temperature, branch geometry and finite source balance verified")

