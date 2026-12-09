"""Cross-check optical and static mechanical isotope response in hexagonal BN."""

import argparse
import json
from math import hypot, isclose, sqrt
from pathlib import Path


def run():
    # Giles et al., supplementary Table S4, ordinary axis, wavenumbers in cm^-1.
    to_h, lo_h, eps_h = 1359.8, 1608.7, 5.32
    to_l, lo_l, eps_l = 1394.5, 1650.0, 5.1
    transferred_lo = lo_h * to_l / to_h
    normalized_h = (lo_h / to_h) ** 2
    normalized_l = (lo_l / to_l) ** 2
    # 2023 monolayer study, separate growths. Integer mass numbers approximate
    # isotope masses; natural nitrogen approximated as 14 in the mass ratio.
    b_l = 0.992 * 10 + 0.008 * 11
    b_h = 0.001 * 10 + 0.999 * 11
    pair_mass_ratio = (14 + b_h) / (14 + b_l)
    raman_ratio = sqrt((1 / b_l + 1 / 14) / (1 / b_h + 1 / 14))
    e_l, se_l, e_h, se_h = 299, 5, 281, 3
    stiffness_ratio = e_l / e_h
    stat_relative = hypot(se_l / e_l, se_h / e_h)
    # Long narrow strip, free transverse strain. Match in-plane cell area.
    rod_ratio = sqrt(stiffness_ratio * pair_mass_ratio)
    assert abs(transferred_lo - lo_l) < 0.4
    assert abs(normalized_l / normalized_h - 1) < 0.0005
    assert not isclose(eps_h * normalized_h, eps_l * normalized_l, rel_tol=0.03)
    assert 3 < (e_l - e_h) / hypot(se_l, se_h) < 3.2
    assert 1.05 < rod_ratio < 1.06
    return {
        "infrared": {
            "heavy_lo_cm_inv": lo_h, "to_cm_inv_heavy_light": [to_h, to_l],
            "predicted_light_lo_cm_inv": transferred_lo, "reported_light_lo_cm_inv": lo_l,
            "reported_minus_prediction_cm_inv": lo_l - transferred_lo,
            "normalized_static_response_heavy_light": [normalized_h, normalized_l],
            "fitted_static_permittivity_heavy_light": [eps_h * normalized_h, eps_l * normalized_l],
        },
        "separate_monolayer_study": {
            "moduli_N_per_m_light_heavy": [e_l, e_h], "standard_errors": [se_l, se_h],
            "modulus_ratio": stiffness_ratio, "ratio_propagated_SE": stiffness_ratio * stat_relative,
            "difference_over_quadrature_SE": (e_l - e_h) / hypot(se_l, se_h),
            "virtual_crystal_raman_ratio": raman_ratio,
            "measured_raman_ratio": 1393.2 / 1358.4,
            "inferred_effective_raman_stiffness_ratio": ((1393.2 / 1358.4) / raman_ratio) ** 2,
            "matched_area_uniaxial_strip_speed_ratio_mass_only": sqrt(pair_mass_ratio),
            "matched_area_uniaxial_strip_speed_ratio_with_moduli": rod_ratio,
            "speed_ratio_propagated_moduli_only_SE": rod_ratio * stat_relative / 2,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = Path(__file__).with_name("independent_results.json")
    result = run()
    if args.check:
        if result != json.loads(out.read_text(encoding="utf-8")):
            raise SystemExit("independent result mismatch")
        print("3142 independent OK")
    else:
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
