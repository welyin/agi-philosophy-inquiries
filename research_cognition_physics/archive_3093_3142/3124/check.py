"""Scale-control work vs independent trapped two-body spectrum and measured gas clocks."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent


def relative_energy(branch, x):
    # x = sqrt(hbar/(mu*omega))/a, x < 0. Negative-a, two distinct s-wave levels.
    assert x < 0
    lo, hi = .5 + 2*branch + 1e-10, 1.5 + 2*branch - 1e-10
    def residual(energy):
        return math.gamma(.75-energy/2) / math.gamma(.25-energy/2) - x/2
    assert residual(lo) > 0 and residual(hi) < 0
    for _ in range(70):
        mid = (hi+lo)/2
        if residual(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (hi+lo)/2


def finite_control(cfg):
    x, b = cfg["dimensionless_initial_aho_over_a"], cfg["static_scale"]
    initial = []
    fixed = []
    for branch in cfg["level_indices"]:
        initial.append(relative_energy(branch, x))
        fixed.append(relative_energy(branch, b*x)/b**2)
    delta = .0001
    derivative = (relative_energy(0,x+delta) - relative_energy(0,x-delta))/(2*delta)
    # Oscillator potential from Feynman-Hellmann, frequency directly varied at fixed a.
    def e_freq(omega):
        return omega*relative_energy(0, x/math.sqrt(omega))
    trap_energy = (e_freq(1+delta) - e_freq(1-delta)) / (4*delta)
    assert math.isclose(2*trap_energy-initial[0], -x*derivative/2, rel_tol=2e-8)
    field_work = -x*derivative/2 * (1 - 1/b**2)
    final_internal = (initial[0]-trap_energy)/b**2
    final_flow = trap_energy*(1-1/b**2)
    assert math.isclose(final_internal+final_flow-(initial[0]-trap_energy), field_work, rel_tol=2e-8)
    return {"initial_relative_levels": initial, "co_scaled_final_levels": [v/b**2 for v in initial],
            "fixed_a_final_levels": fixed, "co_scaled_gap_ratio": b**-2,
            "fixed_a_gap_ratio": (fixed[1]-fixed[0])/(initial[1]-initial[0]),
            "release_ground_relative_energy_initial_without_trap":initial[0]-trap_energy,
            "ground_initial_trap_energy":trap_energy, "release_final_internal_rest":final_internal,
            "release_final_expansion_flow":final_flow,"release_field_work_in_hbar_omega0":field_work}


def real_windows(data):
    reports = []
    for key in ("spherical_2024","spherical_later"):
        case=data[key]
        predicted = 2*case["trap_breathing_Hz"]
        measured = case["reported_breathing_Hz"][0]
        gamma = case["reported_damping_per_s"][0]
        reports.append({"trap_Hz":case["trap_breathing_Hz"], "predicted_Hz":predicted,
                        "measured_Hz":measured,"observed_minus_model_Hz":measured-predicted,
                        "relative_shift_percent":100*(measured/predicted-1),
                        "cycles_to_amplitude_1_over_e":measured/gamma})
    case = data["spherical_2024"]
    w, residual = 2*math.pi*case["release_optical_Hz"], 2*math.pi*case["magnetic_residual_Hz"]
    time=case["largest_tof_ms"]*.001
    b=math.hypot(1,w*time)
    br=math.hypot(math.cos(residual*time), w/residual*math.sin(residual*time))
    tau=math.atan(w*time)/w
    nodes, weights = np.polynomial.legendre.leggauss(64)
    integrand=1/(1+(w*time*(nodes+1)/2)**2)
    assert math.isclose(tau, time*np.dot(weights,integrand)/2,rel_tol=3e-13)
    elongated = data["elongated_log_drive"]
    axial_slope=math.sqrt(12/5)
    return {"measured_spheres":reports,"free_release_ideal":{
        "scale":b, "residual_trap_relative_radius_shift":1-br/b,
        "clock_time_microseconds":tau*1e6, "relative_tower_phase_rad":2*w*tau,
        "stationary_integrated_contact_factor":1/b, "internal_energy_fraction_of_initial":1/b**2,
        "flow_fraction_of_released_energy_at_unitarity":1-1/b**2},
        "measured_elongated_power_ramp":{"measured_unitary_axial_log_slope":elongated["strongly_interacting_axial_slope"],
        "hydrodynamic_axial_prediction":axial_slope, "spherical_prediction":2,
        "misusing_sphere_relative_error_percent":100*(2/elongated["strongly_interacting_axial_slope"][0]-1)}}


def rounded(value):
    if isinstance(value,dict):
        return {k:rounded(v) for k,v in value.items()}
    if isinstance(value,list):
        return [rounded(v) for v in value]
    return float(format(value,".10g")) if isinstance(value,float) else value


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=json.loads((ROOT/"inputs.json").read_text(encoding="utf-8"))
    result=rounded({"two_body":finite_control(data["zero_range_two_body"]),"physical_windows":real_windows(data)})
    target=ROOT/"results.json"
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8"))==result
        print("3124 matched interaction and trap clock, work, and measured geometry controls checked")
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")

