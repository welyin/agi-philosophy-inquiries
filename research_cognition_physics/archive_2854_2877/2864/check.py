"""Joint late-read event, with an explicit single-pass transverse bandwidth budget."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def error_budget(f, s, p_lo, p_hi, state_error, dp, er, b):
    gamma = s * (dp + (f + dp) * ((1 + er)**2 - 1))
    multiplier = 4 * (1 + er)**2
    ideal = p_lo * f * s / 2
    def lower(cap):
        return ideal - 2 * (cap * state_error + p_hi * gamma + b)
    return {"ideal_lower":ideal, "cap_only":lower(multiplier*s),
            "flavor_qualified_cap":lower(multiplier*(f + dp)*s),
            "largest_background_for_positive_qualified_bound":ideal/2 - multiplier*(f + dp)*s*state_error - p_hi*gamma}

def calculate():
    cfg=read(HERE / "inputs.json")
    def source(key): return read(HERE / cfg[key])
    relay=source("relay")
    relay_cfg=source("relay_inputs")
    weak=source("weak")
    weak_cfg=source("weak_inputs")
    old=source("packet")
    p_lo,p_hi=source("color")["one_way_all_trials_probability_interval"]
    state_error=relay_cfg["preparation_instrument_half_diamond_error"] + p_hi*(relay["post_error"]+cfg["extra_storage_error"])
    qmax=old["central_momentum_eV"] * old["relative_momentum_radius"]
    q=cfg["test_pupil_radius_eV"]
    assert 0 < q < qmax
    overlap_upper=(qmax*1e-9)**2/(4*math.pi)
    overlap_trial=3*(q*1e-9)**2/(16*math.pi)
    phi=q*cfg["target_transverse_radius_m"]/old["hbar_c_eVm"]
    trial_ratio=overlap_trial/weak_cfg["integrated_packet_overlap_GeV2"]
    eta=weak["pulse_area"]*trial_ratio
    s=math.sin(2*eta)**2/4
    s_old=weak["per_incident_e_flavor"]
    b=cfg["false_joint_flag_per_start"]
    dp=weak_cfg["flavor_probability_error"]
    er=weak_cfg["relative_accepted_operator_error"]
    rows={}
    for k,run in source("fit")["runs"].items():
        f=run["fitted_points"]["delta_minus70"]["forward"]
        distance=1000*run["common_baseline_km"]
        wait=2*distance/relay_cfg["physical_light_speed_m_s"]+cfg["additional_signal_and_hardware_delay_s"]
        assert relay["ready_to_late_decode_s"] < wait < cfg["archive_and_target_storage_s"]
        budgets={}
        for label, strength, background in [("old_overlap",s_old,b), ("restricted_packet",s,b),
                                             ("restricted_packet_with_scaled_background",s,b*s/s_old)]:
            budgets[label]=error_budget(f,strength,p_lo,p_hi,state_error,dp,er,background)
        assert budgets["restricted_packet"]["flavor_qualified_cap"] < 0
        assert budgets["restricted_packet_with_scaled_background"]["flavor_qualified_cap"] > 0
        rows[k]={"vacuum_antimu_to_antie":f, "herald_then_signal_and_flight_time_s":wait,
                 "qL_over_p_source_radius_m":distance*q/old["central_momentum_eV"], "bounds":budgets}
    assert overlap_upper < weak_cfg["integrated_packet_overlap_GeV2"]
    return {"shared_state_error":state_error,"old_weak_per_e":s_old,"old_packet_max_eV":qmax,
            "equal_band_overlap_upper_GeV2":overlap_upper,"trial_overlap_GeV2":overlap_trial,
            "trial_fractional_transverse_loss_bound":math.sin(phi)**2,"trial_weak_per_e":s,
            "rescaled_background":b*s/s_old,"conditions_by_flight":rows}

def same(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(same(v,y[k]) for k,v in x.items())
    return math.isclose(x,y,rel_tol=3e-12,abs_tol=1e-95)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    output=calculate()
    path=HERE / "results.json"
    if args.check:
        assert same(output,read(path))
    else:
        path.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(output["equal_band_overlap_upper_GeV2"],output["trial_weak_per_e"],output["rescaled_background"])
