"""Directional NRIXS counterexample and low-temperature Fe center contrasts."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def contrast(a, b):
    diff, error = a[0] - b[0], math.hypot(a[1], b[1])
    return {"difference": diff, "quoted_errors_in_quadrature": error,
            "z_if_fit_errors_independent": diff / error}


def run(inp):
    data = inp["table_I_80K"]
    centers = {t: contrast(data[t]["center_mm_s"], data["bulk"]["center_mm_s"])
               for t in ["55", "28", "10", "7"]}
    c = inp["counterexample"]
    theta = math.radians(c["grazing_angle_deg_from_plane"])
    a = math.sin(theta)**2
    energies = c["phonon_support_meV"]
    conversion = 1000 * c["J_per_meV"] / (c["isotope_mass_u"] * c["mass_constant_kg"] * c["c_m_s"])
    models = {"A": (0.5, 0.0), "B": (0.5 - a / (1-a), 1.0)}
    q_high = {k: (1 - a) * wxy + a * wz for k, (wxy, wz) in models.items()}
    assert math.isclose(q_high["A"], q_high["B"], abs_tol=1e-14)
    by_model = {}
    for key, (wxy, wz) in models.items():
        assert 0 <= wxy <= 1 and 0 <= wz <= 1
        frequencies = 2*wxy+wz
        vals = []
        for temp in c["temperatures_K"]:
            k = [e / (4 * math.tanh(e / (2 * c["kB_meV_K"] * temp))) for e in energies]
            kinetic = (3 - frequencies)*k[0] + frequencies*k[1]
            vals.append(-conversion*kinetic)
        by_model[key] = {"weight_high_mode_in_plane": wxy, "weight_high_mode_normal": wz,
                         "projected_high_mode_weight": q_high[key],
                         "sod_mm_s_at_80_and_300K": vals, "cooling_shift_mm_s": vals[0]-vals[1]}
    mA, mB = by_model["A"], by_model["B"]
    # At a second normal-incidence measurement or at the magic angle the trace is identifiable.
    w_first = (2/3)/(1-a)
    assert math.isclose(w_first * (1-a), 2/3) and math.isclose(w_first * a + 1-w_first, 1/3)
    du = contrast(inp["table_V_U_at_room_T_meV"]["10"], inp["table_V_U_at_room_T_meV"]["bulk"])
    return {"cold_centers_film_minus_bulk_mm_s": centers,
            "10_minus_28ML_center_mm_s": contrast(data["10"]["center_mm_s"],data["28"]["center_mm_s"]),
            "10_minus_28ML_A23": contrast(data["10"]["A23"],data["28"]["A23"]),
            "table_V_10_minus_bulk_U_meV": du,
            "conditional_room_temp_10_minus_bulk_isotropic_SOD_mm_s":
                    [-conversion*du["difference"]/2, conversion*du["quoted_errors_in_quadrature"]/2],
            "counterexample_two_mode_directional_DOS": by_model,
            "identical_directional_spectra_B_minus_A": {
                "SOD_at_80K_mm_s": mB["sod_mm_s_at_80_and_300K"][0]-mA["sod_mm_s_at_80_and_300K"][0],
                "cooling_shift_mm_s": mB["cooling_shift_mm_s"]-mA["cooling_shift_mm_s"]},
            "magic_angle_degrees_from_film_plane": math.degrees(math.asin(math.sqrt(1/3))),
            "trace_average_from_grazing_and_normal_weights": [w_first, 1-w_first]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    inp = json.loads((HERE / "independent_inputs.json").read_text(encoding="utf8"))
    out = run(inp)
    target = HERE / "independent_results.json"
    if args.check:
        assert json.loads(target.read_text(encoding="utf8")) == out
        print("3888 independent check OK")
    else:
        target.write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")
