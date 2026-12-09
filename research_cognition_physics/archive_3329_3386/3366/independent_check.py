"""The spin chain's one-particle thermal response and its first connected pair."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
KB = 0.08617333262145  # meV/K
GAS = 8.31446261815324  # J/(mol K)


def mass_ratios():
    c = lambda angle: math.cos(math.pi * angle)
    r2 = 2*c(1/5)
    r4, r5 = 2*r2*c(7/30), 2*r2*c(2/15)
    return np.array([1., r2, 2*c(1/30), r4, r5, 2*r2*c(1/30), r2*r4, r2*r5])


def thermal_rapidities(points, span=4.):
    # Uniform trapezoid on a region with negligible tails. The finely sampled
    # difference of two rapidities also resolves the narrowest scattering block.
    rapidity = np.linspace(-span, span, points)
    measure = np.full(points, (rapidity[1]-rapidity[0]) / (2*math.pi))
    measure[[0, -1]] *= .5
    return rapidity, measure


def one_body(gaps, thermal_energy, points):
    theta, measure = thermal_rapidities(points)
    energy = gaps[:, None] * np.cosh(theta)
    boltzmann = np.exp(-energy/thermal_energy)
    # Densities per unit length, multiplied by hbar*c. C is in units of k_B.
    n = (energy * boltzmann) @ measure
    heat = (energy * (energy/thermal_energy)**2 * boltzmann) @ measure
    return n, heat


def first_pair(mass, thermal_energy, points):
    theta, measure = thermal_rapidities(points)
    e = mass*np.cosh(theta)
    z = np.exp(-e/thermal_energy)
    difference = theta[:, None] - theta
    kernel = np.zeros_like(difference)
    for fraction in (2/3, 2/5, 1/15):
        sine = math.sin(math.pi*fraction)
        kernel -= 2*sine*np.cosh(difference)/(np.sinh(difference)**2 + sine**2)
    phase = (e*z*measure)[:, None] * (z*measure)[None, :] * kernel
    pair_energy = e[:, None] + e
    phase_heat = float(np.sum(phase*(pair_energy/thermal_energy)**2))
    statistics_heat = float(-.5*measure @ (e*(2*e/thermal_energy)**2*z**2))
    # C/k_B = beta^2 (log Z)'' in inverse temperature. A direct central
    # difference checks the energy multiplicities for both order-two terms.
    step = 1.e-5
    def pair_log_partition(relative_change):
        two = np.exp(-2*relative_change*e/thermal_energy)
        shifted = phase*np.exp(-relative_change*pair_energy/thermal_energy)
        return float(np.sum(shifted) - .5*measure @ (e*z**2*two))
    derivative = (pair_log_partition(step) + pair_log_partition(-step)
                  - 2*pair_log_partition(0.))/step**2
    assert math.isclose(derivative, phase_heat+statistics_heat, rel_tol=2.e-6)
    return statistics_heat, phase_heat


def sector(temperature, v, source, points):
    gaps = source["IN12"]["zone_center_meV"][0]*mass_ratios()
    thermal = KB*temperature
    n, c = one_body(gaps, thermal, points)
    stat, phase = first_pair(gaps[0], thermal, points)
    # hbar*c in meV Å; c has been supplied in m/s.
    spacing = source["projected_spacing_A_used_in_paper"]
    per_site = spacing/(0.6582119569 * v * .01)
    return {
        "temperature_K": temperature,
        "common_speed_m_s": v,
        "light_density_per_Co_site": n[0]*per_site,
        "one_body_C_per_mol_Co_J_mol_K": GAS*float(sum(c))*per_site,
        "second_and_third_density_over_first": (n[1:3]/n[0]).tolist(),
        "second_and_third_heat_over_first": (c[1:3]/c[0]).tolist(),
        "pair_statistics_and_phase_heat_over_third": [stat/c[2], phase/c[2]],
        "pair_total_heat_over_first": (stat+phase)/c[0],
        "relative_exponents_two_vs_third": math.exp(-(2*gaps[0]-gaps[2])/thermal),
        "negative_over_positive_transfer_light_gap": math.exp(-gaps[0]/thermal),
    }


def calorimetry(low, high, gap):
    # Ratio (C/T)_low/(C/T)_high. This positive-mixture bound works for any
    # density of single-particle energies supported above gap.
    boltzmann_bound = (high/low)**3 * math.exp(-gap/KB*(1/low-1/high))
    gaps = gap*mass_ratios()
    _, c_low = one_body(gaps, KB*low, 385)
    _, c_high = one_body(gaps, KB*high, 385)
    ratios = (high/low)*(c_low/c_high)
    return {
        "low_high_temperatures_K": [low, high], "hypothetical_entire_min_gap_meV": gap,
        "arbitrary_DOS_boltzmann_or_free_boson_upper": boltzmann_bound,
        "arbitrary_DOS_free_fermion_upper": boltzmann_bound*(1+math.exp(-gap/(KB*high)))**2,
        "common_velocity_eight_shells_ratio": high/low*sum(c_low)/sum(c_high),
        "any_positive_velocities_eight_shells_lower_upper": [float(min(ratios)), float(max(ratios))],
    }


def run():
    cfg = json.loads((BASE/"inputs.json").read_text(encoding="utf8"))
    ba = cfg["Ba_neutron"]
    rows = []
    for item in ["LET", "IN12"]:
        t, v = ba[item]["T_K"], ba[item]["published_speed_m_s"]
        row = sector(t, v, ba, 385)
        coarse = sector(t, v, ba, 257)
        compare(row, coarse)
        rows.append(row)
    first = ba["IN12"]["zone_center_meV"][0]
    gap_above_third = (2-mass_ratios()[2])*first
    return {
        "E8_gap_ratios": mass_ratios().tolist(), "Ba_ideal_chain_at_two_setups": rows,
        "Ba_two_threshold_minus_third_meV": gap_above_third,
        "Ba_temperature_at_tenfold_exponential_separation_K": gap_above_third/(KB*math.log(10)),
        "Ba_common_velocity_change_in_absolute_thermal_response_at_same_T":
            ba["IN12"]["published_speed_m_s"] / ba["LET"]["published_speed_m_s"],
        "CoNb_5T_plateau_benchmark": calorimetry(.5, .75, .4),
    }


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            compare(a[key], b[key])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            compare(x, y)
    else:
        assert math.isclose(a, b, rel_tol=2.e-9, abs_tol=0.), (a, b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    path = BASE/"independent_results.json"
    if args.check:
        compare(result, json.loads(path.read_text(encoding="utf8")))
        print("3366 independent E8 thermal weights, interacting pair and CoNb calorimetry verified")
    else:
        path.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
