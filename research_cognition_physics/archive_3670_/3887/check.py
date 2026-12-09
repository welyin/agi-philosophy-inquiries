"""Bound vibrational time dilation with a measured second spectral moment."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def evaluate(c):
    k, hbar, speed = c["kB_J_K"], c["hbar_J_s"], c["speed_m_s"]
    mass = c["isotope_mass_u"] * c["atomic_mass_unit_kg"]
    temp = 273.15 + c["oven_celsius"]
    span = c["oven_symmetric_offset_K"]
    coefficient = 1e15 * k / (2 * mass * speed**2)
    classical = 3 * coefficient
    observed = c["measured_tower_coefficient_abs_1e15_K"]
    force = c["force_constant_N_m"]
    ref_temp = (c["bulk_vibrational_energy_meV"]-c["bulk_vibrational_free_energy_meV"]) / (
        c["bulk_entropy_kB"] * 0.08617333262)
    factor = hbar**2 / (12 * mass * k**2)

    def average_lower_bound(force_value, steps=4096):
        # Monotonically increasing integrand. Left/right sums enclose average.
        lo = temp - span
        dx = 2 * span / steps
        def at(T):
            return classical * math.exp(-factor * force_value / T**2)
        left = math.fsum(at(lo+j*dx) for j in range(steps)) / steps
        return left, left + (at(temp+span)-at(lo))/steps

    avglo, avghi = average_lower_bound(force)
    assert avghi-avglo < 0.00001
    assert classical > avghi > avglo > observed
    lo,hi = 0., 1000.
    for _ in range(50):
        mid = (lo+hi)/2
        if average_lower_bound(mid,512)[0] > observed:
            lo = mid
        else:
            hi = mid
    fcrit = lo
    # This is a necessary second-moment threshold under the stated class,
    # allowing arbitrary mode spectra, not an estimate of the actual force.
    assert average_lower_bound(fcrit-0.15)[0] > observed
    assert average_lower_bound(fcrit+0.15)[1] < observed
    corr = [(avglo/observed-1, classical/observed-1)]
    for i, v in enumerate(c["net_fraction_of_gravity_corrected_full_short"]):
        corr.append([v*x for x in corr[0]])
    return {"T_range_K":[temp-span,temp+span],
            "reference_temperature_from_rounded_F_U_S_K":ref_temp,
            "coefficient_unit":"1e-15 per K, magnitudes",
            "reference_Cv_slope":coefficient*c["measured_Cv_kB"],
            "reference_Cv_reported_width_contribution":coefficient*c["measured_Cv_width_kB"],
            "classical_upper":classical,
            "force_spectral_bound_on_averaged_slope":[avglo,classical],
            "left_right_averaging_error":avghi-avglo,
            "bound_vs_tower_gap_at_centers":avglo-observed,
            "bound_gap_at_high_force_and_high_tower_one_width":
                average_lower_bound(force+c["force_constant_width_N_m"])[0]-
                (observed+c["tower_coefficient_width_1e15_K"]),
            "force_N_m_needed_to_admit_central_tower_slope_at_least_approx":fcrit,
            "transfer_bias_as_fraction_full_gravity_effect_using_central_net_correction":corr[1],
            "transfer_bias_as_fraction_short_gravity_effect_using_central_net_correction":corr[2]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    c = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    result = evaluate(c)
    digits = lambda x: round(x, 8)
    result = {k: [digits(x) for x in v] if isinstance(v, (list,tuple)) else
              digits(v) if isinstance(v,float) else v for k,v in result.items()}
    path = HERE / "results.json"
    if args.check:
        assert result == json.loads(path.read_text(encoding="utf8"))
        print("3887 thermal spectral bound and redshift sensitivity verified")
    else:
        path.write_text(json.dumps(result,indent=2) + "\n",encoding="utf8")
