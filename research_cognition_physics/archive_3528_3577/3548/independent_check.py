"""Reconstruct 6Li radial collective modes from Altmeyer et al., Table I."""
import argparse
import json
import math
from pathlib import Path


# B, 1/(kF a), slosh/Hz, individual fit width, compression/Hz, width,
# ellipticity and anharmonicity corrections in 1e-4.
DATA = [
    (727.8, 2.21, 292.7, .5, 596.3, .6, 48, 20),
    (735.1, 1.96, 298.6, .5, 602.8, .8, 60, 26),
    (742.5, 1.75, 294.5, .5, 593.2, .7, 33, 28),
    (749.8, 1.55, 296.3, .4, 599.0, .7, 38, 28),
    (760.9, 1.27, 296.0, .4, 592.3, .7, 58, 24),
    (771.9, 1.03, 293.6, .7, 586.2, .8, 41, 27),
    (834.1, 0., 287.5, .7, 519.4, .9, 55, 94),
    (757.2, 1.07, 605.0, .9, 1210.9, 1.2, 32, 13),
    (768.2, .87, 592.5, .7, 1186.6, 1.2, 36, 16),
    (775.6, .75, 590.2, .4, 1170.2, 2.1, 28, 14),
    (782.2, .64, 604.8, .9, 1187.1, 1.6, 29, 16),
    (801.3, .38, 586.8, .7, 1135.2, 1.2, 33, 24),
    (812.3, .24, 586.5, .7, 1106.9, 1.6, 30, 33),
    (834.1, 0., 596.3, .9, 1089.0, 1.2, 48, 40),
    (849.1, -.14, 583.2, .7, 1046.7, 3.7, 29, 47),
]


def gas_parameter_root(x):
    return (2.5 ** .2 / math.sqrt(8 * math.pi)) * (.60 / x) ** 1.2


def result():
    # Integrate the parabolic density in 3D, with the common radial Jacobian.
    shape_ratio = (math.gamma(3.5) * math.gamma(4.5)
                   / (math.gamma(5.) * math.gamma(3.)))
    coefficient = (3 / 16) * 128 / (15 * math.sqrt(math.pi)) * shape_ratio
    assert abs(coefficient - 105 * math.sqrt(math.pi) / 256) < 2e-15
    rows = []
    for i, (field, x, slosh, ds, compression, dc, ell, anh) in enumerate(DATA):
        scale = 1 + (anh - ell) * 1e-4
        fc = scale * compression / slosh
        bounds = [scale * (compression - dc) / (slosh + ds) - .005 * fc,
                  scale * (compression + dc) / (slosh - ds) + .005 * fc]
        row = {"trap_uK": 1.8 if i < 7 else 7.3, "field_G": field, "inverse_kFa": x,
               "measured_Hz_slosh_compression": [slosh, compression],
               "fit_widths_Hz": [ds, dc], "corrections_1e-4_elliptic_anharmonic": [ell, anh],
               "corrected_frequency_ratio": fc, "illustrative_expanded_box": bounds}
        if x >= 1.:
            s = gas_parameter_root(x)
            shift_bounds = [2 * coefficient * gas_parameter_root(x * 1.04),
                            2 * coefficient * gas_parameter_root(x * .96)]
            ratios = [(b - 2) / shift for b in bounds for shift in shift_bounds]
            row.update({"molecular_peak_gas_parameter_TF": s ** 2,
                        "central_LHY_fraction_of_molecular_mu_MF": 32*s/(3*math.sqrt(math.pi)),
                        "first_order_LHY_ratio": 2 * (1 + coefficient * s),
                        "multiplicative_shift_gain_box": [min(ratios), max(ratios)]})
        rows.append(row)
    cal, held = rows[0], rows[5]
    monotone_factor = (cal["inverse_kFa"] / held["inverse_kFa"]) ** 1.2
    predicted = 2 + (cal["corrected_frequency_ratio"] - 2) * monotone_factor
    gain_a, gain_b = cal["multiplicative_shift_gain_box"], held["multiplicative_shift_gain_box"]
    assert gain_a[0] > gain_b[1]
    return {"raw_source": "10.1103/PhysRevLett.98.040401, Table I",
            "molecular_scattering_ratio": .6, "radial_LHY_coefficient": coefficient,
            "unitarity_hydro_independent_ratio": math.sqrt(10 / 3),
            "unitarity_observed_shallow_deep": [rows[6]["corrected_frequency_ratio"],
                                                rows[13]["corrected_frequency_ratio"]],
            "transfer_727p8_to_771p9": {"fixed_shift_ratio": monotone_factor,
                "one_gain_predicts": predicted, "observed": held["corrected_frequency_ratio"],
                "two_gain_boxes": [gain_a, gain_b]}, "rows": rows}


def tidy(v):
    if isinstance(v, dict):
        return {k: tidy(a) for k, a in v.items()}
    if isinstance(v, list):
        return [tidy(a) for a in v]
    return float(f"{v:.10g}") if isinstance(v, float) else v


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("independent_results.json")
    table = tidy(result())
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != table:
            raise SystemExit("3548 independent results mismatch")
        print("3548 independent OK")
    else:
        path.write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
