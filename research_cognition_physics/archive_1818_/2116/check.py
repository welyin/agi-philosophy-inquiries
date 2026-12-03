"""Two independently metered isothermal works and an untrained heat/line test."""
import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def free(gap, temp):
    return gap/2 + temp*math.log(-math.expm1(-gap/temp))


def occupation(gap, temp):
    return 1/math.expm1(gap/temp)


def entropy(gap, temp):
    return (gap/temp)*occupation(gap, temp)-math.log(-math.expm1(-gap/temp))


def heat(first, last, temp):
    return temp*(entropy(last, temp)-entropy(first, temp))


def invert(first, temperature, work_difference):
    ratio = math.tanh(first/(4*temperature))*math.exp(work_difference/temperature)
    if not 0 < ratio < 1:
        raise ValueError("No finite positive single-mode gap.")
    return 4*temperature*math.atanh(ratio)


def simpson(function, start, stop, panels=192):
    h = (stop-start)/panels
    total = function(start)+function(stop)
    for i in range(1, panels):
        total += (2 if i % 2 == 0 else 4)*function(start+i*h)
    return total*h/3


def clean(x):
    if isinstance(x, dict):
        return {key: clean(v) for key, v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    if isinstance(x, float):
        return round(x, 10) if abs(x) > 5e-11 else 0.0
    return x


def calculate():
    params = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    source = json.loads((HERE/params["source"]).read_text(encoding="utf-8"))
    calibration = json.loads((HERE/params["receipt"]).read_text(encoding="utf-8"))["calibration"]
    parent = json.loads((HERE/params["parent"]).read_text(encoding="utf-8"))
    first = params["first_spacing"]
    cold = params["cold_temperature_in_E0"]
    hot = cold*params["temperature_ratio"]
    assert hot == 2*cold and abs(occupation(first,cold)-source["mean_thermal_quanta"]) < 1e-12
    blind_temp = cold*params["heldout_temperature_over_cold"]
    readings = params["registered_work_on_compressed_branch"]
    difference = readings["hot"]-readings["cold"]
    decoded = invert(first, cold, difference)
    uncertainty = 2*readings["absolute_error_per_work"]
    gap_box = [invert(first,cold,difference-uncertainty), invert(first,cold,difference+uncertainty)]
    test_heat = heat(first,decoded,blind_temp)
    heat_box = sorted(heat(first,gap,blind_temp) for gap in gap_box)
    physical = params["benchmark"]
    target = physical["omega_c_over_omega0_at_end"]
    assert abs(decoded-target) < 1e-12
    installed = physical["distance_dependent_installation_energy_change_E0"]
    def spacing(x):
        return first+(target-first)*x

    def physical_work_density(x,temp):
        return installed+(target-first)*(.5+occupation(spacing(x),temp))
    for name,temp in [("cold",cold),("hot",hot)]:
        assert abs(simpson(lambda x: physical_work_density(x,temp),0,1)-readings[name]) < 2e-10

    # Thermodynamic rectangle check by integrating independently in the T direction.
    mean_drop = simpson(lambda t: entropy(first,t)-entropy(decoded,t),cold,hot)/(hot-cold)
    assert abs(mean_drop-difference/(hot-cold)) < 1e-10
    # Two positive, uncoupled equal-frequency modes can reproduce both force traces.
    def gap_hidden(x):
        delta = ((free(spacing(x),hot)-free(first,hot))
                 -(free(spacing(x),cold)-free(first,cold)))
        return invert(first,cold,delta/2)
    def alternative_offset(x):
        return installed*x+free(spacing(x),cold)-free(first,cold)-2*(free(gap_hidden(x),cold)-free(first,cold))
    residual=0.
    for j in range(101):
        x=j/100
        for t in (cold,hot):
            one=installed*x+free(spacing(x),t)-free(first,t)
            two=alternative_offset(x)+2*(free(gap_hidden(x),t)-free(first,t))
            residual=max(residual,abs(one-two))
    assert residual < 1e-12
    hidden_last = gap_hidden(1.)
    hidden_heat = 2*heat(first,hidden_last,blind_temp)
    probability = math.cos(math.pi*params["parent_phase_in_pi"]/2)**2
    assert abs(probability-parent["trigger_prob_by_local_phase_in_pi"]["0.333333"]) < 1e-12
    internal_change=decoded*(.5+occupation(decoded,blind_temp))-first*(.5+occupation(first,blind_temp))+installed
    work3=installed+free(decoded,blind_temp)-free(first,blind_temp)
    assert abs(internal_change-work3-test_heat) < 1e-12
    q_sudden=-calibration["spring"]*calibration["d"]**2/(2*source["omega"])
    return clean({"units":"E0=hbar omega0, in round 2114 E0=J/64; entropy unit kB",
        "work_difference":difference,"upper_open_for_single_mode":-cold*math.log(math.tanh(first/(4*cold))),
        "inferred_gap":decoded,"inferred_gap_interval":gap_box,"single_mode_heat_interval":heat_box,
        "blind_T":blind_temp,"blind_heat_to_mode":test_heat,"blind_work_on_mode":work3,
        "blind_internal_energy_change":internal_change,"entropy_drop_mean_over_T":mean_drop,
        "entropy_drop_at_cold_hot":[-heat(first,decoded,t)/t for t in (cold,hot)],
        "fixed_curvature_translation":{"swept_area":params["swept_width_l"]*params["stage_travel_l"],
                                      "reversible_heat":0,"trigger_quench_then_equilibrate_heat_E0":q_sudden},
        "two_modes":{"individual_last_gap":hidden_last,"last_offset":alternative_offset(1.),
                     "two_work_traces_max_residual":residual,"blind_heat":hidden_heat,
                     "heat_difference":abs(test_heat-hidden_heat)},
        "unread_phi_pi_over_three":{"accepted_preparations_bright_weight":probability,
                                   "quasistatic_heat_per_ready":probability*test_heat,
                                   "quasistatic_heat_per_four_pack_trials":[probability*test_heat*p for p in source["inventory_ready"]["routed"]]},
        "swept_area_per_branch":params["swept_width_l"]*params["stage_travel_l"]})


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args=parser.parse_args()
    result=calculate()
    encoded=(json.dumps(result, sort_keys=True, ensure_ascii=False, indent=2)+"\n").encode()
    path=HERE/"results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8"))==result
    else:
        path.write_bytes(encoded)
    print(hashlib.sha256(encoded).hexdigest()[:12])


if __name__ == "__main__":
    main()
