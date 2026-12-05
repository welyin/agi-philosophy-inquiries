"""Nickel directional Debye-Waller readout, signed angular transfer and energy tests."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def fixed_circle_radius_pm(q, ratio):
    # Exact random-phase circle on the low-q, first monotone branch.
    angles = 2*math.pi*np.arange(512)/512
    left, right = 0.0, 8.0
    for _ in range(55):
        mid = (left+right)/2
        amplitude = np.mean(np.cos(q*mid*np.cos(angles)))
        if amplitude**2 > ratio:
            left = mid
        else:
            right = mid
    return (left+right)/2


def compute(data):
    obs, constants = data["reported_final_article"], data["constants"]
    mass = constants["atomic_mass_Ni_u"]*constants["atomic_mass_unit_kg"]
    hbar = constants["h_J_s"]/(2*math.pi)
    meV = constants["e_J_per_eV"]*1e-3
    q = 4*math.pi/obs["lattice_constant_pm"]
    freq = obs["phonon_DOS_peak_THz"]*1e12
    omega = 2*math.pi*freq
    d_min, d_max = obs["Faraday_demagnetization_range"]
    spin_per_D = obs["magnetic_moment_per_atom_muB"]/obs["Ni_magnetomechanical_g"]*hbar

    def quantities(ratio, d):
        s_pm2 = 2*abs(math.log(ratio))/q**2
        inertia = mass*s_pm2*1e-24
        spin = d*spin_per_D
        return {
            "anisotropic_difference_pm2": s_pm2/2, "radius_pm": math.sqrt(s_pm2),
            "capacity_at_8THz_in_hbar": inertia*omega/hbar,
            "max_fraction_of_spin_loss_at_8THz": min(1.,inertia*omega/spin),
            "minimum_rms_frequency_for_full_transfer_THz": spin/(2*math.pi*inertia*1e12),
            "min_energy_for_full_transfer_meV": spin**2/(inertia*meV),
            "energy_if_all_measured_plane_variance_at_8THz_meV": inertia*omega**2/meV,
            "two_time_antisymmetric_cross_moment_at_quarter_cycle_if_full_8THz_pm2":
                spin/(mass*omega)*1e24,
            "inverse_test_required_D_for_matching_pure_8THz": inertia*omega/spin_per_D,
        }

    red, red_width = obs["ratio_for_Ni010"]
    blue, blue_width = obs["ratio_for_Ni100"]
    cases = {}
    for name, ratio in [("Ni010", red), ("Ni100", blue)]:
        cases[name] = {str(d): {k:round(v,10) for k,v in quantities(ratio,d).items()}
                       for d in (d_min,d_max)}
    corners = [quantities(r, d) for r in (red-red_width,red+red_width) for d in (d_min,d_max)]
    envelope = {key:[round(min(row[key] for row in corners),10),round(max(row[key] for row in corners),10)]
                for key in ["min_energy_for_full_transfer_meV","minimum_rms_frequency_for_full_transfer_THz",
                            "inverse_test_required_D_for_matching_pure_8THz"]}
    # Identical positional law and spin for two hypothetical spectra. Independent
    # circular Gaussian modes add their covariance matrices without changing the law.
    target = quantities(red,d_min)["minimum_rms_frequency_for_full_transfer_THz"]
    low, high = 6.,8.
    high_weight = (target-low)/(high-low)
    assert 0 < high_weight < 1
    mean_square = (1-high_weight)*low**2 + high_weight*high**2
    assert np.isclose((1-high_weight)*low+high_weight*high,target)
    assert mean_square>target**2
    circle = fixed_circle_radius_pm(q,red)
    gaussian = cases["Ni010"][str(d_min)]["radius_pm"]
    assert abs(circle/gaussian-1)<1e-3
    phases = 2*math.pi*np.arange(1024)/1024
    p = np.column_stack((np.cos(phases),np.sin(phases)))
    propagations = []
    for hand in (1,-1):
        # Same points in both preparations; opposite senses of rotation.
        future = np.column_stack((np.cos(phases+hand*math.pi/2),np.sin(phases+hand*math.pi/2)))
        propagations.append(np.mean(p[:,0]*future[:,1]-p[:,1]*future[:,0]))
    assert np.allclose(propagations,[1,-1])
    return {
        "round":2383, "use_figure_2b_constrained_channels":cases,
        "source_sensitivity_rectangle_not_CI_red":envelope,
        "blue_one_width_radius_sensitivity_pm":[round(quantities(r,d_min)["radius_pm"],10)
                                               for r in (blue-blue_width,blue+blue_width)],
        "source_spin_loss_hbar": [round(d*spin_per_D/hbar,10) for d in (d_min,d_max)],
        "exact_first_branch_random_circle_radius_pm": round(circle,10),
        "same_signed_spin_distinct_spectra_example": {"single_THz":round(target,10),
            "alternative_THz":[low,high], "fraction_of_plane_variance_in_high_mode":round(high_weight,10),
            "alternative_energy_over_single":round(mean_square/target**2,10)},
        "quarter_period_at_8THz_fs":1e15/(4*freq),
        "central_sensitivity_two_time_cross_moment_full_minus_zero_pm2":
            [round(quantities(red,d)["two_time_antisymmetric_cross_moment_at_quarter_cycle_if_full_8THz_pm2"],10)
             for d in (d_min,d_max)],
        "simulated_to_absorption_estimated_energy_ratio_not_measured_heat":
            obs["simulated_angular_motion_energy_meV_atom"]/obs["laser_absorption_estimate_meV_atom"],
        "dornes_Fe_two_response_likelihoods_from_public_numbers": "undetermined",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    raw = (json.dumps(compute(data),indent=2,allow_nan=False)+"\n").encode()
    target = HERE/"results.json"
    if args.check:
        if target.read_bytes()!=raw:
            raise SystemExit("2383 result mismatch")
    else:
        with target.open("xb") as out:
            out.write(raw)
    print("2383 PASS "+hashlib.sha256(raw).hexdigest()[:12])
