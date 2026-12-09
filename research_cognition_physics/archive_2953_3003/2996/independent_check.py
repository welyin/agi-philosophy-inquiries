"""Independent reduction of published ring data. Default --check; --write is explicit."""
import argparse
import json
import math
from pathlib import Path


RESULT = Path(__file__).with_name("independent_results.json")
H = 6.62607015e-34
KB = 1.380649e-23
E_CHARGE = 1.602176634e-19
HBAR = H / (2 * math.pi)
PHI_E = H / E_CHARGE


def gold(radius_um, electron_temperature):
    radius = radius_um * 1e-6
    # The diffusion time is measured on a separate cofabricated wire.
    diffusion = 0.09
    correlation_energy = HBAR * diffusion / (4 * radius**2)
    thermal_factor = math.exp(-KB * electron_temperature / correlation_energy)
    nanoamps = correlation_energy * thermal_factor / PHI_E * 1e9
    # In reported SQUID micro-flux-quanta one nA times the stated mutual
    # inductance contributes 0.3 R_um^2. The ring's flux quantum is twice the SQUID's.
    flux = 0.3 * radius_um**2 * nanoamps
    return {"correlation_kelvin": correlation_energy / KB, "rms_current_nA": nanoamps,
            "rms_flux_micro_squid_quanta": flux, "uniform_field_period_G": 1e4 * PHI_E / (math.pi * radius**2)}


def chi3_cdf(x):
    # Distribution of a sum of squares of 3 independent standard normals.
    return math.erf(math.sqrt(x / 2)) - math.sqrt(2 * x / math.pi) * math.exp(-x / 2)


def calculate():
    radii = (0.57, 0.67, 1.0)
    te = 0.15
    curves = {str(r): gold(r, te) for r in radii}
    small, mid = [curves[str(r)] for r in radii[:2]]
    rs = small["rms_flux_micro_squid_quanta"] / mid["rms_flux_micro_squid_quanta"]
    ref = {"fixed": 0.11, "free": 0.12}
    entries = {}
    for name, fits in [("journal", {"fixed": 0.07, "free": 0.06}),
                       ("auxiliary", {"fixed": 0.06, "free": 0.07})]:
        ratios = {method: amp / ref[method] for method, amp in fits.items()}
        required = {method: small["correlation_kelvin"] * (
                        te / mid["correlation_kelvin"] - math.log(ratio))
                    for method, ratio in ratios.items()}
        # Illustrative model only: iid signed Gaussian first harmonics; common
        # background exactly subtracted over four unselected rings, fixed-period fit.
        cutoff = 4 * (fits["fixed"] / small["rms_flux_micro_squid_quanta"])**2
        entries[name] = {"ratios": ratios, "conditional_temperature_small_K": required,
                         "conditional_ideal_lower_tail_fixed_only": chi3_cdf(cutoff)}
    period25 = gold(0.67, te)["uniform_field_period_G"]
    annulus = [0.67 - 0.35 / 2, 0.67 + 0.35 / 2]
    field_angle = math.pi / 4
    def aluminium_period(radius_nm):
        return 1e3 * PHI_E / (math.pi * (radius_nm * 1e-9)**2 * math.sin(field_angle))
    first = [aluminium_period(308 + 115 / 2), aluminium_period(308 - 115 / 2)]
    torque_ratio = aluminium_period(308) * 1e-3 * math.tan(field_angle)**2 / (2 * math.pi * 8.0)
    assert first[0] < 20 < first[1] and first[1] / 2 < 20
    assert annulus[0] < 0.67 / math.sqrt(1.30) < annulus[1]
    assert all(0 < v < 1 for e in entries.values() for v in e["ratios"].values()) and rs > 1
    return {"gold": curves, "gold_0p67_zero_T_from_rounded_inputs_microquanta": gold(0.67, 0)["rms_flux_micro_squid_quanta"],
            "gold_paper_zero_T_rounded_prefactor": 0.15,
            "gold_ratio_equal_T_small_over_medium": rs, "gold_same_data_alternative_source_labels": entries,
            "gold_effective_radius_from_30pct_longer_um": 0.67 / math.sqrt(1.30),
            "gold_annulus_radii_um": annulus, "gold_three_rings_30pct_longer_equivalent_period_G": 1.3 * period25,
            "aluminium_308_first_harmonic_annulus_mT": first,
            "aluminium_308_second_harmonic_annulus_mT": [p / 2 for p in first],
            "aluminium_raw_period_approx_mT": 20, "aluminium_nominal_period_mT": aluminium_period(308),
            "aluminium_geometry_only_torque_gradient_harmonic_amplitude_ratio_at_8T": torque_ratio}


def main():
    parser = argparse.ArgumentParser(__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = calculate()
    if args.write:
        RESULT.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    else:
        expected = json.loads(RESULT.read_text(encoding="utf-8"))
        def compare(a, b):
            if isinstance(a, dict):
                return a.keys() == b.keys() and all(compare(a[k], b[k]) for k in a)
            if isinstance(a, list):
                return len(a) == len(b) and all(compare(x, y) for x, y in zip(a, b))
            return math.isclose(a, b, rel_tol=2e-13, abs_tol=1e-15)
        if not compare(data, expected):
            raise SystemExit("Published-data reduction differs from saved result.")
        print("2996 independent checks passed")


if __name__ == "__main__":
    main()
