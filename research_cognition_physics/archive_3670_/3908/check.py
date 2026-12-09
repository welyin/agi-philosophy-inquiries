"""Check Reed S4 projected displacements and a two-position Newtonian benchmark."""
import argparse
from decimal import Decimal, localcontext
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def projected(record):
    return (complex(*record["c01"]) + math.sqrt(2) * complex(*record["c12"])).conjugate()


def pack(z):
    return [z.real, z.imag]


def fit_tail_bound(record, levels):
    # Three rounded populations, each within 0.0005 of the printed value.
    tail = max(0.0, 1 - sum(record["p"]) + 0.0015)
    p2 = record["p"][2] + 0.0005
    return math.sqrt(3 * p2 * tail) + math.sqrt(levels - 1) * tail


def gradient_weights(offsets, sensor):
    return [(sensor - a) ** -3 - (sensor + a) ** -3 for a in offsets]


def ddot(v, w):
    return sum(x * y for x, y in zip(v, w))


def direct_derivative(offsets, sensor, mode, mass, gravity, step):
    # 65 digits avoid subtractive cancellation at femtometre excursion.
    with localcontext() as ctx:
        ctx.prec = 65
        dec = lambda x: Decimal(str(x))
        def field(x):
            field_sum = Decimal(0)
            for offset, participation in zip(offsets, mode):
                a = dec(offset) + dec(participation) * x / 2
                field_sum += (dec(sensor) - a) ** -2 + (dec(sensor) + a) ** -2
            return -dec(gravity) * dec(mass) * field_sum
        return float((field(dec(step)) - field(-dec(step))) / (2 * dec(step)))


def calculate(d):
    z = {f"{n}_{end}": projected(d[f"state{n}"][end])
         for n in (3, 4) for end in ("in", "out")}
    gain = z["3_out"] / z["3_in"]
    predict = gain * z["4_in"]
    xzp, freq = d["xzp_m"], d["f_mech_Hz"]
    h, gravity = d["constants"]["h_J_s"], d["constants"]["G_SI"]
    mass = h / ((2 * math.pi) ** 2 * 2 * freq * xzp ** 2)
    g0 = d["g0_over_2pi_Hz"]
    s = d["source_model"]
    offsets = [a * 1e-6 for a in s["pair_offsets_um"]]
    sensors = [s["calibration_position_um"] * 1e-6, s["holdout_position_um"] * 1e-6]
    g1, g2 = [gradient_weights(offsets, pos) for pos in sensors]
    u, v = g1[1:]
    mode_a = [1., 1., 0.]
    mode_b = [1., (u*u-v*v)/(u*u+v*v), 2*u*v/(u*u+v*v)]
    slopes = [[-gravity * mass * ddot(kernel, mode) for kernel in (g1, g2)]
              for mode in (mode_a, mode_b)]
    for mode, result in zip((mode_a, mode_b), slopes):
        assert math.isclose(ddot(mode, mode), 2, rel_tol=1e-13)
        for pos, slope in zip(sensors, result):
            discrete = direct_derivative(offsets, pos, mode, mass, gravity,
                                         s["rounding_displacement_m"])
            assert math.isclose(discrete, slope, rel_tol=1e-12)
    assert math.isclose(slopes[0][0], slopes[1][0], rel_tol=1e-13)
    assert not math.isclose(slopes[0][1], slopes[1][1], rel_tol=1e-2)
    assert z["3_out"].real > 0 and z["4_out"].imag < 0
    return {
        "projected_b_real_imag": {key: pack(val) for key, val in z.items()},
        "gain_from_3": pack(gain), "row4_prediction": pack(predict),
        "row4_difference_pred_minus_observed": pack(predict - z["4_out"]),
        "row4_distance_in_b": abs(predict - z["4_out"]),
        "row4_distance_in_fm_quadrature_pair": 2*xzp*1e15*abs(predict-z["4_out"]),
        "fit_only_max_tail_in_b_with_population_rounding": {
            f"{n}_{end}": fit_tail_bound(d[f"state{n}"][end], d["fit_levels"])
            for n in (3,4) for end in ("in","out")},
        "mechanical_projected_fm": {
            str(n): pack(2*xzp*1e15*z[f"{n}_out"]) for n in (3,4)},
        "row3_eigenfrequency_quadratures_Hz_magnitude_convention": pack(2*g0*z["3_out"]),
        "row3_upper_intracavity_sideband_magnitude_over_carrier_projected":
            g0*abs(z["3_out"])/math.hypot(d["kappa_over_2pi_Hz"]/2,freq),
        "single_photon_force_magnitude_N": h*g0/xzp,
        "effective_mass_kg_from_nominal_xzp": mass,
        "stiffness_N_m": mass*(2*math.pi*freq)**2,
        "pair_patterns": [mode_a, mode_b],
        "source_acceleration_derivative_s_minus2_rows_A_B_columns_cal_hold": slopes,
        "external_response_ratios_hold_to_cal": [y/x for x,y in slopes],
        "holdout_force_field_difference_m_s2_at_1fm": abs(slopes[0][1]-slopes[1][1])*1e-15,
        "assumed_one_reading_error_over_field_difference":
            s["example_sensor_absolute_error_m_s2"] / (abs(slopes[0][1]-slopes[1][1])*1e-15)
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    out = calculate(json.loads((ROOT/"inputs.json").read_text(encoding="utf8")))
    content = json.dumps(out, indent=2, ensure_ascii=False) + "\n"
    target = ROOT/"results.json"
    if args.check:
        expected = json.loads(target.read_text(encoding="utf8"))
        def match(a, b):
            if isinstance(a, dict):
                assert set(a) == set(b)
                for k in a: match(a[k], b[k])
            elif isinstance(a, list):
                assert len(a) == len(b)
                for x,y in zip(a,b): match(x,y)
            else:
                assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-40), (a,b)
        match(out, expected)
        print("3908 projected motion, two gravitational stations and finite differences OK")
    else:
        print(content, end="")


if __name__ == "__main__":
    main()
