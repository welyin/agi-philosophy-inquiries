"""Signed angular-impulse predictions from axisymmetric flux. Run with --check."""
import argparse
from fractions import Fraction
import json
from math import pi, dist
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def kernel_scan(xs, ys, scale):
    points = sorted(set([0] + xs + ys))
    levels = []
    scores = {"uniform": 0.0, "inner_only": 0.0, "optimal": 0.0}
    for left, right in zip(points, points[1:]):
        color_tail = sum(x > left for x in xs) / len(xs)
        weak_tail = sum(y > left for y in ys) / len(ys)
        delta = weak_tail - color_tail
        dx = (right - left) / scale
        levels.append([left, right, delta])
        scores["uniform"] += delta * dx
        scores["inner_only"] += delta * dx * (left < scale)
        scores["optimal"] += abs(delta) * dx
    return levels, scores


def whole_turns(cycles):
    return (cycles + 0.5) % 1 - 0.5


def calc():
    p = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))
    xs, ys, a = (p[k] for k in ("color_radius_squared_mm2", "weak_radius_squared_mm2",
                                  "scale_radius_squared_mm2"))
    q1, q2 = p["color_charge_e"], p["weak_charge_e"]
    norm = q2 * len(ys)
    assert norm == -q1 * len(xs)
    levels, kernels = kernel_scan(xs, ys, a)
    uniform, capped, extremal = (lambda x: x/a, lambda x: min(x/a, 1.0),
                                  lambda x: 1.0 - abs(x/a - 1.0))
    impulses = {}
    for (key, flux) in zip(("uniform", "inner_only", "optimal"), (uniform, capped, extremal)):
        impulses[key] = -(q1 * sum(map(flux, xs)) + q2 * sum(map(flux, ys)))
        assert abs(impulses[key] + norm * kernels[key]) < 1e-12
    quantum = p["planck_J_s"] / p["elementary_charge_C"]
    alpha = float(Fraction(*p["pair_inner_flux"]))
    alias = p["alias_extra_flux_quanta"]
    alias_rows = []
    for extra in (0, alias):
        pair = [alpha, alpha + extra]
        mech = [-q1 * pair[0], -q2 * pair[1]]
        annular_field = norm * (pair[1] - pair[0])
        total = len(xs) * mech[0] + len(ys) * mech[1]
        assert abs(total + annular_field) < 1e-12
        samples = p["flux_ramp_samples"]
        unwrapped = []
        jumps = []
        for z, end in zip((q1, q2), pair):
            theta = [whole_turns(z * end * j/samples) for j in range(samples + 1)]
            increments = [whole_turns(b - a0) for a0, b in zip(theta, theta[1:])]
            jumps.append(max(map(abs, increments)))
            unwrapped.append(sum(increments))
        assert dist(unwrapped, [-v for v in mech]) < 1e-12
        alias_rows.append(dict(individual_impulses_hbar=mech, net_mechanical_hbar=total,
                               field_change_hbar=annular_field,
                               wrapped_endpoint_cycles=[whole_turns(z*f) for z, f in zip((q1,q2),pair)],
                               max_observed_phase_step_cycles=max(jumps), unwrapped_cycles=unwrapped))
    delta_wrap = dist(alias_rows[0]["wrapped_endpoint_cycles"], alias_rows[1]["wrapped_endpoint_cycles"])
    assert delta_wrap < 1e-12
    phase_margin = 0.5 - alias_rows[-1]["max_observed_phase_step_cycles"] - 2*p["per_sample_phase_noise_bound_rad"]/(2*pi)
    assert phase_margin > 0
    rows = p["jlab_table3"]["rows"]
    gain = rows[0][2] / rows[0][0]**2
    beam = []
    for radius, voltage, slope, width in rows:
        # mm² -> m² and m rad -> mm mrad cancel; G -> T supplies 10^-4.
        direct = p["elementary_charge_C"]/(2*p["electron_mass_kg"]*p["speed_of_light_m_s"]) * 1e-4 * radius**2
        predicted = gain * radius**2
        beam.append(dict(kV=voltage, rms_mm=radius, ideal_gaussian_absolute_slope=direct,
                         first_station_normalized_slope=predicted, observed_slope=slope,
                         observed_fit_width=width, observed_over_transferred=slope/predicted,
                         propagated_calibration_fit_error_only=predicted*rows[0][3]/rows[0][2]))
    return dict(round=3193, signed_tail_levels_in_radius_squared_units=levels,
                predicted_packet_impulses_hbar=impulses,
                W1_area_mm_squared=pi*a*kernels["optimal"],
                design_field_bound_T=quantum/(pi*a*1e-6),
                two_radius_phase_lifts=alias_rows, sampling_margin_cycles=phase_margin,
                closed_cycle_mechanical_hbar={"charged_rings":-norm,"radial_return":norm,"net":0},
                jlab_table3=beam, nature_1980_reported_agreement_scale=p["graham_lahoz"]["reported_fractional_agreement_scale"])


def rounded(value):
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return float(f"{value:.10g}") if isinstance(value, float) else value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = rounded(calc())
    saved = ROOT / "results.json"
    if args.check:
        assert output == json.loads(saved.read_text(encoding="utf-8"))
        print("3193 signed flux, optimal bound, winding and beam holdouts verified")
    else:
        saved.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
