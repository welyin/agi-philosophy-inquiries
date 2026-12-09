"""Double-pulsar timing at fixed shape and measured advance of periastron."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
D = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
C = D["constants"]
P = D["P_days"] * 86400
NB = 2 * math.pi / P
YEAR = C["days_per_year"] * 86400
DEG_YEAR = YEAR * 180 / math.pi
MSUN = C["Tsun_s"] * C["c_m_per_s"] ** 3 / C["G_SI"]
SPIN = D["spin_Hz"] * 2 * math.pi
SDOT = 2 * math.pi * (D["spin_dot_Hz_per_s"] + D["spin_Hz"] * D["period_dot_external"] / P)
IREF = D["inertia45_benchmark"] * 1e38


def bisect(func, lo, hi):
    assert func(lo) < 0 < func(hi)
    for _ in range(60):
        mid = (lo + hi) / 2
        if func(mid) < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def orbit(total):
    e = D["e"]
    e2 = e * e
    speed = (C["Tsun_s"] * total * NB) ** (1 / 3)
    base = NB * D["projected_axis_s"] / speed / D["shapiro_s"]

    def shape_equation(xb):
        return xb - base * (1 + (3 - (1 - xb) * xb / 3) * speed ** 2)

    xb = bisect(shape_equation, 0.1, 0.9)
    xa = 1 - xb
    fo = (39 * xa**2 / 4 + 27 * xb**2 / 4 + 15 * xa * xb) / (1 - e2)
    fo -= 13 * xa**2 / 4 + xb**2 / 4 + 13 * xa * xb / 3
    omega_base = NB * DEG_YEAR * 3 * speed**2 * (1 + fo * speed**2) / (1 - e2)
    omega_lt = -DEG_YEAR * NB**2 * IREF * SPIN * (4 + 3 * xb / xa)
    omega_lt /= total * MSUN * C["c_m_per_s"]**2 * (1 - e2)**1.5
    eccentric = (1 + 73 * e2 / 24 + 37 * e2**2 / 96) / (1 - e2)**3.5
    decay_quad = -192 * math.pi / 5 * speed**5 * xa * xb * eccentric
    loss = -2 * P * IREF * SPIN * SDOT / (C["c_m_per_s"]**2 * total * MSUN)
    return {"total_Msun": total, "B_Msun": total * xb, "periastron_base": omega_base,
            "LT_deg_year": omega_lt, "radiative_Pdot": decay_quad + D["period_dot_radiation_3p5PN"],
            "spin_energy_Pdot": loss}


def fit(j):
    def mismatch(total):
        s = orbit(total)
        return s["periastron_base"] + j * s["LT_deg_year"] - D["periastron_deg_per_year"]
    return orbit(bisect(mismatch, 2.5, 2.7))


def compute():
    ref = fit(1)
    reference_rate = ref["radiative_Pdot"] + ref["spin_energy_Pdot"]
    examples = []
    for j in D["response_J_examples"]:
        s = fit(j)
        s["weight_J"] = j
        s["weight_E_matching_reference"] = (reference_rate - s["radiative_Pdot"]) / s["spin_energy_Pdot"]
        s["delta_Shapiro_range_ns"] = (s["B_Msun"] - ref["B_Msun"]) * C["Tsun_s"] * 1e9
        s["delta_Pdot_with_energy_weight_one"] = s["radiative_Pdot"] + s["spin_energy_Pdot"] - reference_rate
        assert abs(s["periastron_base"] + j * s["LT_deg_year"] - D["periastron_deg_per_year"]) < 1e-12
        examples.append(s)
    h = 0.0001
    slope_j = (fit(1+h)["radiative_Pdot"] - fit(1-h)["radiative_Pdot"]) / (2*h)
    slope_mass = (orbit(ref["total_Msun"]+h)["radiative_Pdot"] - orbit(ref["total_Msun"]-h)["radiative_Pdot"]) / (2*h)
    b = ref["spin_energy_Pdot"]
    ell = -ref["LT_deg_year"]
    residual = D["period_dot_intrinsic"] - D["published_radiation_period_dot"]
    deltar = abs(examples[-1]["delta_Shapiro_range_ns"])
    delta = D["rotation_curvature_example"]
    assert abs(ref["radiative_Pdot"] - D["published_radiation_period_dot"]) < 2e-18
    assert abs(D["period_dot_observed"]-D["period_dot_external"]-D["period_dot_intrinsic"]) < 1e-24
    assert abs(ref["LT_deg_year"] / D["inertia45_benchmark"] / -3.77e-4 - 1) < 0.005
    assert abs(b / D["inertia45_benchmark"] / 2.3e-17 - 1) < 0.03
    return {"common_source": {"loss_power_W": -IREF * SPIN * SDOT, "loss_kg_s": -IREF * SPIN * SDOT / C["c_m_per_s"]**2,
            "I45": D["inertia45_benchmark"], "ratio_loss_to_negative_LT": b / ell,
            "energy_response_if_I_curved": (1 + 3 * delta) / (1 + delta)},
            "fit_at_fixed_omega_shape": examples,
            "readout_budget": {"measured_minus_published_radiative": residual,
            "conditional_energy_weight": residual / b, "width_from_intrinsic_only": D["sigma_period_dot_intrinsic"] / b,
            "d_radiative_d_weight_J": slope_j, "d_radiative_d_total_msun_at_fixed_shape": slope_mass,
            "mass_width_for_one_energy_unit_solar": b / abs(slope_mass),
            "Shapiro_range_width_in_unit_J_shifts": D["shapiro_range_sigma_s"] * 1e9 / deltar,
            "unfitted_16year_Roemer_envelope_s": math.pi * D["projected_axis_s"] * (16*YEAR/P)**2 * b}}


def canonical(obj):
    if isinstance(obj, dict):
        return {key: canonical(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [canonical(value) for value in obj]
    if isinstance(obj, float):
        return float(format(obj, ".9g"))
    return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = HERE / "results.json"
    out = canonical(compute())
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == out
        print("3523 OK")
    else:
        path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
