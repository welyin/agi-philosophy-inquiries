"""Optically stationary housings and a moving internal gravitational source mode."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))


def solve(cfg):
    previous = read(cfg["previous_result"])
    radius = previous["R_m"]
    amplitude = previous["field_difference_m_s2"]
    reference_mass = cfg["whole_mass_each_kg"]
    mass = cfg["core_mass_each_kg"]
    assert 0 < mass < reference_mass
    phi = (1+math.sqrt(5))/2
    a = phi/math.sqrt(1+phi**2)
    def field(q):
        radial = 2*a*q*(2*radius-q)/(radius**2*(radius-q)**2)
        tangential = 2*a*q/(radius**2+(a*q)**2)**1.5
        return cfg["G_SI"]*mass*(radial+tangential)
    lo, hi = 0., 1e-6
    assert field(hi) > amplitude
    for _ in range(70):
        q = (lo+hi)/2
        if field(q) < amplitude:
            lo = q
        else:
            hi = q
    q = (lo+hi)/2
    assert math.isclose(field(q),amplitude,rel_tol=5e-15)
    meter = cfg["optical_and_thermal_example"]
    h = meter["constants"]["h_J_s"]
    hbar = h/(2*math.pi)
    kB = meter["constants"]["kB_J_K"]
    c = meter["constants"]["c_m_s"]
    lambda_m = meter["lambda_m"]
    n = meter["incident_photons_per_pulse"]
    omega = 2*math.pi*meter["f_Hz"]
    mass_mode = 2*mass*(1+a**2)
    q0 = math.sqrt(hbar/(2*mass_mode*omega))
    q_thermal = q0 / math.sqrt(math.tanh(hbar*omega/(2*kB*meter["T_K"])))
    q_read = lambda_m/(8*math.pi*math.sqrt(n*meter["readout_efficiency"]))
    impulse_mean = 2*h*n/lambda_m
    impulse_rms = 2*h*math.sqrt(n)/lambda_m
    assert math.isclose(q_read*impulse_rms, hbar/(2*math.sqrt(meter["readout_efficiency"])))
    target = meter["allowed_fraction_of_full_signal"]*q
    windows = {}
    for label, dt in [("one_second",meter["example_delay_s"]), ("quarter_period",math.pi/(2*omega))]:
        s, co = math.sin(omega*dt), math.cos(omega*dt)
        response = s/(mass_mode*omega)
        components = [abs(co)*q_read,abs(s)*q_thermal,abs(response)*impulse_rms]
        pair_width = math.sqrt(2)*math.hypot(*components)
        windows[label] = {"delay_s":dt,"phase_readout_pm":components[0]*1e12,
                          "unobserved_thermal_momentum_pm":components[1]*1e12,
                          "quantum_impulse_pm":components[2]*1e12,
                          "mean_reflection_displacement_pm":response*impulse_mean*1e12,
                          "pair_rms_pm":pair_width*1e12,"pair_rms_over_goal":pair_width/target}
    return {"R_m":radius,"external_ranges_change_m":0,"total_A_to_B_mass_first_moment_kg_m":[0,0,0],
            "core_north_nm":q*1e9,"core_equator_nm":a*q*1e9,"central_acceleration_m_s2":field(q),
            "differential_goal_nm":target*1e9,"M_mode_kg":mass_mode,"k_N_per_m":mass_mode*omega**2,
            "zero_point_pm":q0*1e12,"thermal_q_RMS_pm":q_thermal*1e12,"optical_phase_RMS_pm":q_read*1e12,
            "pulse_energy_J":n*h*c/lambda_m,"mean_impulse_N_s":impulse_mean,"quantum_impulse_RMS_N_s":impulse_rms,
            "windows":windows,"LPF_density_over_position_component":cfg["LISA_Pathfinder"]["inhomogeneity_nm_s2"]/cfg["LISA_Pathfinder"]["item_position_nm_s2"]}


def equal(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(equal(v, w) for v, w in zip(a, b))
    return math.isclose(a, b, rel_tol=2e-12, abs_tol=1e-35)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = solve(read("independent_inputs.json"))
    if args.write:
        (HERE/"independent_results.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    else:
        assert equal(data,read("independent_results.json"))
        print("3895 independent OK")
