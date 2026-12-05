"""Transport budget for an equal-time compact massive Dirac mode in a boost tube."""
import argparse
import json
import math
from fractions import Fraction as F
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def bump_norm(power):
    return sum(2*F((-1)**i * math.comb(2*power, i), 2*i+1) for i in range(2*power+1))


def integral_tent(t, T):
    return t - t*abs(t)/(2*T)


def run(d):
    thermal = read(ROOT / d["physical_heat_cargo"])
    old = read(ROOT / d["gap_and_acceleration_data"])
    conversion = d["old_time_per_proper_time_unit"]
    n, width = d["envelope_order"], d["transverse_half_width_old"]
    i0 = bump_norm(n)
    # Direct polynomial integration of the derivative squared, independent of its closed form.
    ider = 4*n*n*sum(2*F((-1)**i*math.comb(2*n-2, i), 2*i+3) for i in range(2*n-1))
    derivative = ider/i0
    assert derivative == F(n*(4*n+1), 2*(2*n-1)) and i0 > F(38, 100)
    T, theta, N = d["proper_half_window_old"], d["integrated_angle"], d["slices"]
    eta = d["lab_pulse_half_width_old"]
    sig, cmass = d["program_position_sigma_old"], d["program_clock_mass"]
    edge = d["transverse_spacelike_cut_old"]
    weights = [(integral_tent(-T+2*T*(j+1)/N, T)-integral_tent(-T+2*T*j/N, T))/T
               for j in range(N)]
    assert min(weights) > 0 and abs(sum(weights)-1) < 1e-14
    field_overlap = 0.5-2*edge/(width*float(i0))
    frozen = math.sin(theta/2)**2
    rows = []
    for base in old["rows"]:
        gap = base["gap"]
        for geometry in base["conditional_boost_readings"]:
            k = geometry["proper_acceleration"]/(4*conversion)
            omega = gap / conversion
            center = 1/k
            wz = d["longitudinal_half_width_times_kappa"]/k
            hf = math.sqrt(d["mass_old"]**2 + float(derivative)*(2/width**2+1/wz**2))
            kf = (center+wz)*hf+0.5
            lip = 2*k*kf+omega/2
            compare_one = theta*lip*T/3
            timespan = 2*math.sinh(k*T)/k
            drift = sig+timespan/(2*cmass*sig)
            # The tents switch as normalized functions of the laboratory time.
            program = theta*timespan*drift/(2*eta**2)
            smearing = theta*eta*(2*math.exp(k*T)*hf + omega/2)
            sampled = theta*lip*T/N
            extra = d["additional_typed_gate_and_readout_error"]
            total = sampled+smearing+program+extra
            max_width = width+wz*math.sinh(k*T)
            max_z_width = wz*math.exp(k*T)
            assert 2*eta < 2*T/N and timespan < edge
            assert max_width < 0.251 and max_z_width < center
            assert compare_one+total < 0.001 and total < 0.0001
            objects = {}
            for name in ["matched", "positive_temperature_hot"]:
                cargo = thermal["cases"][name]
                key = "low_probe_excited" if gap == 2 else "unconditional_upper_excitation"
                p = cargo[key]
                center_out = p+(1-2*p)*frozen
                lower = abs(1-2*p)*math.sin(theta)*field_overlap/2-compare_one
                objects[name] = {"initial_p": p, "frozen_out": center_out,
                                 "regional_out_interval": [center_out-compare_one-total,
                                                           center_out+compare_one+total],
                                 "point_port_error_floor_for_continuous_target": lower}
            rows.append({"gap": gap, "acceleration_factor": geometry["factor"], "kappa_old": k,
                         "norm_hf_upper": hf, "norm_Kf_upper": kf, "boost_and_clock_lipschitz": lip,
                         "target_to_frozen_half_diamond": compare_one, "time_sampling_error": sampled,
                         "finite_static_pulse_error": smearing, "autonomous_program_error": program,
                         "total_regional_half_diamond": total, "lab_duration_old": timespan,
                         "max_lab_transverse_half_width": max_width, "max_lab_longitudinal_half_width": max_z_width,
                         "null_rocket_mass_ratio_before_contact_load": math.exp(2*k*T),
                         "cargo": objects})
    assert max(r["total_regional_half_diamond"] for r in rows) < 0.0001
    min_high = min(r["cargo"]["matched"]["point_port_error_floor_for_continuous_target"]
                   for r in rows if r["gap"] > 2)
    assert min_high > 0.05
    return {"round": 2794, "status": "PASS", "half_diamond_convention": True,
            "norm_integral": str(i0), "derivative_ratio": str(derivative),
            "spacelike_occupied_mode_overlap_squared_lower": field_overlap,
            "frozen_population_flip": frozen, "rows": rows,
            "certified_point_port_floor_matched_high_exceeds": 0.05,
            "regional_mode_permissions_required": True, "thermal_ratio_certified": False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run(read(ROOT / "inputs.json"))
    target = ROOT / "results.json"
    if args.check:
        assert read(target) == result
    else:
        target.write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print("2794 PASS")


if __name__ == "__main__":
    main()
