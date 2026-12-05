"""Spherical dust light cone, inventory, LTB perturbation, initial wall curvature."""

import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss


HERE = Path(__file__).resolve().parent
READ = lambda filename: json.loads(filename.read_text(encoding="utf-8"))
NODES, WEIGHTS = leggauss(96)


def integrate(function, a, b):
    return float(0.5 * (b - a) * np.dot(WEIGHTS, function(a + (NODES + 1) * (b - a) / 2)))


def compact_dust_echo(compactness, length, wall_inverse_eV, hbar, gravity):
    root = math.sqrt(compactness)
    core_GeV = length / (1e-9 * wall_inverse_eV)
    ratio = integrate(lambda x: np.sqrt(1 - compactness * x**2 / 16), 0, 1)
    # Proper time in units of Rc, time from maximal expansion.
    time = lambda eta: (eta + math.sin(eta)) / (2 * root)
    mirror_angle = math.asin(root / 4)
    edge_angle = math.asin(root)
    return_time = time(2 * mirror_angle)
    assert abs(2 * return_time - ratio) < 2e-15
    core_mass = compactness * core_GeV / (2 * gravity)
    proper_to_misner = 3 * integrate(lambda x: x**2 / np.sqrt(1 - compactness * x**2), 0, 1)
    return {"L": length, "C": compactness, "normalized_echo": ratio,
            "central_roundtrip_time_s": return_time * hbar * length / wall_inverse_eV,
            "remaining_central_time_s": (time(edge_angle) - return_time) * hbar * length / wall_inverse_eV,
            "density_GeV4": 3 * compactness / (8 * math.pi * gravity * core_GeV**2),
            "misner_sharp_mass_GeV": core_mass, "material_rest_energy_GeV": core_mass * proper_to_misner,
            "proper_to_misner": proper_to_misner}


def ltb_metric(x, time, compactness, amplitude):
    # q regular at origin, with measured q and logarithmic slope budget.
    q = compactness + amplitude * (1 + x*x)
    x_qprime = 2 * amplitude * x*x
    eta = time * math.sqrt(q)
    for _ in range(6):
        eta -= (eta + math.sin(eta) - 2 * time * math.sqrt(q)) / (1 + math.cos(eta))
    a = (1 + math.cos(eta)) / 2
    a_q = -time * math.tan(eta/2) / (2 * math.sqrt(q))
    return (a + a_q * x_qprime) / math.sqrt(1 - q*x*x)


def ltb_echo(compactness, amplitude, steps):
    # Integrate proper t/Rc along an outward and reflected inward ray.
    time = 0.0
    h = 0.25 / steps
    for outward in (True, False):
        direction = 1 if outward else -1
        for n in range(steps):
            x = n*h if outward else 0.25-n*h
            k1 = ltb_metric(x, time, compactness, amplitude)
            k2 = ltb_metric(x+direction*h/2, time+h*k1/2, compactness, amplitude)
            k3 = ltb_metric(x+direction*h/2, time+h*k2/2, compactness, amplitude)
            k4 = ltb_metric(x+direction*h, time+h*k3, compactness, amplitude)
            time += h * (k1+2*k2+2*k3+k4)/6
    return 2*time


def stable_dust():
    s_max, eta_max, x_max, q_err = 0.55, 0.32, 0.251, 0.001
    q_max = 0.321
    assert eta_max + math.sin(eta_max) > 2*s_max*math.sqrt(q_max)
    a_q = s_max**2/(2*math.cos(eta_max/2)**2*(1+math.sin(eta_max)/eta_max))
    denom = 1-x_max**2*q_max
    metric_error = 2*a_q*q_err / math.sqrt(denom) + x_max**2*q_err/(2*denom**1.5)
    time_lip = math.sqrt(q_max) * math.tan(eta_max/2)/math.sqrt(denom)
    path_length = 2*x_max
    bound = 2 * path_length * metric_error * math.exp(time_lip*path_length)
    assert bound < 0.00022
    long_time, long_angle = 0.9, 0.53
    assert long_angle + math.sin(long_angle) > 2*long_time*math.sqrt(q_max)
    long_aq = long_time**2/(2*math.cos(long_angle/2)**2*(1 + math.sin(long_angle)/long_angle))
    long_spatial_lower = (1+math.cos(long_angle))/2-long_aq*q_err
    assert long_spatial_lower > long_time
    return {"normalized_echo_error_bound_due_to_measured_mass_profile": bound,
            "all_core_metric_lower_up_to_t_over_Rc_0p9": long_spatial_lower,
            "remaining_per_echo_instrument_error_example": 0.0004,
            "positive_density_numerator_lower": 3*(0.04-q_err)-q_err}


def wall_ratio(q_out, d, length):
    off = math.log(3) / (2*length)
    return 3*(2-q_out/(d-off))/(2-q_out/(d+off))


def result():
    base = READ(HERE.parent / "2840" / "inputs.json")
    small = READ(HERE.parent / "2839" / "results.json")
    gate = small["r6p5_central"]["small_coupling_open_example"]["full_time_s"]
    k = base["wall_inverse_length_eV"]
    gravity = base["planck_energy_GeV"]**(-2)
    hbar = 6.582119569e-16
    echo = [compact_dust_echo(c, size, k, hbar, gravity) for size in (1,64) for c in (0.04,0.32)]
    stable = stable_dust()
    holdouts = []
    for row in echo[:2]:
        for amp in (-0.00035, 0., 0.00035):
            direct = ltb_echo(row["C"], amp, 256)
            alt = ltb_echo(row["C"], amp, 384)
            assert abs(direct-alt) < 1e-12
            assert abs(direct - row["normalized_echo"]) < stable["normalized_echo_error_bound_due_to_measured_mass_profile"]
            holdouts.append({"C": row["C"], "q_perturbation": amp, "normalized_echo": direct})
    difference = echo[0]["normalized_echo"] - echo[1]["normalized_echo"]
    net = difference-2*(stable["normalized_echo_error_bound_due_to_measured_mass_profile"]+0.0004)
    assert net > 0.0016
    cutoff = lambda t: 1-10*t**3+15*t**4-6*t**5
    dust_factor = 1+0.3*integrate(lambda t: (1+0.1*t)**2 * cutoff(t), 0., 1.)
    assert abs(dust_factor - 1.15875) < 1e-14
    layouts = []
    for d, size in [(5, 1),(5, 44),(5, 64),(1.5, 64)]:
        vals = [wall_ratio(c*dust_factor, d, size) for c in (0.04,0.32)]
        mass_delta = .001 * (dust_factor+(dust_factor-1)/3)
        robust_gap = wall_ratio(.04*dust_factor+mass_delta,d,size) - wall_ratio(.32*dust_factor-mass_delta,d,size)
        layouts.append({"r0_over_Rc":d, "L":size, "wall_curvature_ratios": vals,
                        "nominal_geometry_separation":vals[0]-vals[1],
                        "guaranteed_separation_after_dust_profile_and_two_0p001_readout_errors": robust_gap-.002})
    critical = max(gate/row["remaining_central_time_s"] for row in echo[:2])
    # At d=5 and L >= critical every ratio is between 3 and the minimum at low L, high C.
    assert 3-wall_ratio(.32*dust_factor,5,critical) < .002
    assert layouts[-1]["guaranteed_separation_after_dust_profile_and_two_0p001_readout_errors"]>.0022
    for row in echo[2:]:
        assert row["central_roundtrip_time_s"]+gate < .9*row["L"]*hbar/k
    threshold = READ(HERE.parent / "2841" / "results.json")
    physical_scalar = threshold["threshold_rows"]["complex_scalar"]["5.5"]["1e-06"]
    old_material = small["r6p5_central"]
    y_old = READ(HERE.parent / "2839" / "inputs.json")["small_matched_yukawa"]
    y_new = 1e-20
    time_fast = gate * y_old / y_new
    # Regime is identical only if the local matrix elements and full loss norm
    # retain the recorded calibration on the new, colour-neutral physical code.
    loss_fast = (4 * 12 * y_new*y_new * physical_scalar["Mc"] / (16*math.pi)
                 * time_fast / (hbar*1e-9))
    loss_scaled = (old_material["small_coupling_open_example"]["four_port_additional_half_diamond_error"]
                   * physical_scalar["Mc"]/old_material["scalar_mass_GeV"] * y_new/y_old)
    assert abs(loss_fast/loss_scaled - 1) < 1e-12
    assert loss_fast < 2e-9 and all(time_fast<row["remaining_central_time_s"] for row in echo[:2])
    assert layouts[0]["guaranteed_separation_after_dust_profile_and_two_0p001_readout_errors"]>.020
    G_w2 = gravity * base["scalar_radial_vev_GeV"]**2
    # For compact external walls, chi(|r|) may have slope <= 2/(0.1 Rc).
    # Both transitions are disjoint. Use support <=8Rc and r >=1.4Rc for either layout.
    scalar_2gm_over_r = 8*math.pi/3 * 8**3/1.4 * G_w2 * (0.5*(64*2/(3*math.sqrt(3))+20)**2+64**2*2/27)
    assert scalar_2gm_over_r < 1e-30
    return {"echoes":echo, "same_material_gate_s":gate, "minimum_conformal_scale_L_for_both_point_times":critical,
            "finite_dust_stability":stable, "independent_inhomogeneous_null_holdouts":holdouts,
            "remaining_echo_separation_after_two_stability_and_readout_budgets":net,
            "total_dust_misner_sharp_over_Mc":dust_factor, "wall_tests":layouts,
            "refitted_material_faster_gate":{"same_local_overlap_GeV":1.0,"y":y_new,
                "pole_mass_GeV":physical_scalar["Mc"],"four_port_gate_time_s":time_fast,
                "four_slot_half_diamond_loss_if_total_width_contract_holds":loss_fast,
                "new_matched_Wilson_GeV_minus2":physical_scalar["Wilson_GeV_minus2"]*(y_new/y_old)**2,
                "two_remaining_central_time_margins_s":[r["remaining_central_time_s"]-time_fast for r in echo[:2]]},
            "external_scalar_bound_for_2Gm_over_r":scalar_2gm_over_r,
            "original_planar_control":{"delta_potential_over_k2w2":3/64,
                     "delta_initial_expansion_rate_over_Gk2w2":3*math.pi/8,
                     "dust_density_difference_to_cancel_over_k2w2":3/32}}


if __name__ == "__main__":
    report = result()
    (HERE / "independent_results.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print("2842 independent: finite echoes, perturbed dust, gate and wall layouts passed")
