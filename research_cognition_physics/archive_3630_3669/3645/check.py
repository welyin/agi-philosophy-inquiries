"""Independent rotational-spectrum and finite-time tests for molecular hydrogen."""

import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def rotor(spec, temperature, rigid_theta=None, last=None):
    energies, weights = [], []
    last = spec["max_J"] if last is None else last
    for j in range(last + 1):
        y = j * (j + 1)
        term = sum(c * y ** power for power, c in enumerate(spec["coefficients_cm_inverse"], 1))
        energy = term * spec["hc_over_kB_K_cm"] if rigid_theta is None else rigid_theta * y
        energies.append(energy)
        weights.append((2 * j + 1) * (3 if j % 2 else 1) * math.exp(-energy / temperature))
    gas_constant = spec["gas_constant_J_mol_K"]
    stats = []
    for parity in (0, 1):
        w, e = weights[parity::2], energies[parity::2]
        z = sum(w)
        mean = sum(a * b for a, b in zip(w, e)) / z
        var = sum(a * (b - mean) ** 2 for a, b in zip(w, e)) / z
        stats.append((z, mean, var))
    (zp, ep, vp), (zo, eo, vo) = stats
    x = zo / (zo + zp)
    extra = gas_constant * x * (1 - x) * ((eo - ep) / temperature) ** 2
    cv_freeze = gas_constant * (1.5 + ((1 - x) * vp + x * vo) / temperature ** 2)
    return {
        "ortho": x,
        "para": 1 - x,
        "U_ortho_minus_para_J_mol": gas_constant * (eo - ep),
        "Cv_equilibrium_J_mol_K": cv_freeze + extra,
        "Cv_same_composition_but_frozen_J_mol_K": cv_freeze,
        "Cv_normal_fixed_3to1_J_mol_K": gas_constant * (1.5 + (0.25 * vp + 0.75 * vo) / temperature ** 2),
        "conversion_part_Cv_J_mol_K": extra,
    }


def old_rate(coeffs, temperature, density):
    a, n, b, c, d, m, p = coeffs
    rho = density / 1000  # kg/m^3 to g/cm^3
    return (a * temperature ** n * rho + b * (c + d * temperature ** -m) * rho ** p) / 1000


def final_fraction(x0, eq, rate, hours):
    loss = -math.expm1(-rate * hours * eq / (1 - eq))
    return eq / (eq / x0 + (1 - eq / x0) * loss)


def rate_from_fraction(x0, eq, end, hours):
    return (1 - eq) / (hours * eq) * (math.log1p(-eq/x0) - math.log1p(-eq/end))


def compute(data):
    spec = data["spectroscopy"]
    gas = data["gas_preparations"]
    kin = data["kinetics"]
    room = rotor(spec, gas["room_K"])
    bath = rotor(spec, gas["bath_K"])
    start = kin["initial_ortho_fraction"]
    rows = []
    for sample in data["finite_samples"]["rows"]:
        temp, hours = sample["T_K"], sample["duration_h"]
        state = rotor(spec, temp)
        eq = state["ortho"]
        rate = old_rate(kin["coefficients"], temp, sample["density_kg_m3_from_EOS"])
        # Primary table V uses unrounded densities. The tabulated rates are a cross-check.
        assert abs(rate * 1000 - sample["old_rate_tableV_per_1000h"]) < 0.02
        pred = final_fraction(start, eq, rate, hours)
        assert math.isclose(rate_from_fraction(start, eq, pred, hours), rate, rel_tol=1e-11)
        width = kin["old_in_sample_max_relative_deviation"]
        read, error = sample["raman_ortho"], sample["raman_width"]
        kr = rate_from_fraction(start, eq, read, hours)
        rows.append({
            "phase": sample["phase"], "ortho_equilibrium": eq,
            "old_rate_per_1000h": rate * 1000,
            "forward_ortho": pred,
            "forward_if_old_rate_varied_by_training_envelope": [
                final_fraction(start, eq, rate * (1 + width), hours),
                final_fraction(start, eq, rate * (1 - width), hours)],
            "Raman_minus_forward": read - pred,
            "new_microwave_fit_predicted_ortho": final_fraction(start, eq, sample["new_microwave_rate_per_1000h"] / 1000, hours),
            "Raman_end_inferred_rate_per_1000h": kr * 1000,
            "relative_rate_factor": kr / rate,
            "relative_rate_box_Raman_width_only": [
                rate_from_fraction(start, eq, read + error, hours) / rate,
                rate_from_fraction(start, eq, read - error, hours) / rate],
            "ideal_rotational_energy_released_J_mol_from_Raman_end": (start - read) * state["U_ortho_minus_para_J_mol"],
            "ideal_rotational_energy_released_J_mol_forward": (start - pred) * state["U_ortho_minus_para_J_mol"],
        })
    # A single, material-independent correction to the old rate: fit liquid, hold supercritical out.
    second = data["finite_samples"]["rows"][1]
    def sc_with_factor(factor):
        return final_fraction(start, rows[1]["ortho_equilibrium"],
                              rows[1]["old_rate_per_1000h"] * factor / 1000, second["duration_h"])
    scale_box = rows[0]["relative_rate_box_Raman_width_only"]
    clean_dm = gas["clean_tube_18h_start_para"] - gas["clean_tube_18h_end_para"]
    return {
        "cryogenic_endpoints": rows,
        "liquid_calibrated_supercritical_prediction": sc_with_factor(rows[0]["relative_rate_factor"]),
        "liquid_calibrated_supercritical_box": [sc_with_factor(scale_box[1]), sc_with_factor(scale_box[0])],
        "gas": {
            "normal_at_294K": room, "equilibrium_at_77K": bath,
            "paper_rigid_model_para_at_77K": rotor(spec, gas["bath_K"], gas["paper_rigid_rotor_theta_K"])["para"],
            "rotational_heat_released_normal_to_eq_at_77K_J_mol": (room["ortho"] - bath["ortho"]) * bath["U_ortho_minus_para_J_mol"],
            "rotational_heat_absorbed_clean_tube_18h_J_mol": clean_dm * room["U_ortho_minus_para_J_mol"],
            "max_ortho_fraction_change_if_J_cut_from_10_to_8": max(
                abs(rotor(spec,t,last=8)["ortho"] - rotor(spec,t)["ortho"])
                for t in (17.9,40.4,77,294)),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = compute(json.loads((HERE / "inputs.json").read_text(encoding="utf-8")))
    path = HERE / "results.json"
    if args.check:
        if result != json.loads(path.read_text(encoding="utf-8")):
            raise SystemExit("3645: archived results differ")
        print("3645: OK")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
