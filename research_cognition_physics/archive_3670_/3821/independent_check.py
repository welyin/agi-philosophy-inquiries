"""Independent HALO comparison using tabled gains, passivity, measured exhaust and support force."""
import argparse
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf8"))


def calculate():
    d=read("independent_inputs.json")
    n,c=d["N"],d["c_m_s"]
    m=d["coating_2021"]
    ret=m["sensing_R"]*(1-m["return_loss"])
    gain=sum(ret**j for j in range(n))
    rows={}
    for row in d["table_2021"]:
        multi,single=row["multi_read_kW"],row["single_read_kW"]
        u1,u14=row["single_expanded_fraction"],row["multi_expanded_fraction"]
        ratio=multi/single
        bounds=[multi*(1-u14)/(single*(1+u1)),multi*(1+u14)/(single*(1-u1))]
        assert bounds[0] < gain < bounds[1]
        rows[str(row["nominal_kW"])]={
            "raw_table_gain":ratio,"ratio_expanded_interval_rectangle":bounds,
            "input_ratio_multi_to_single_needed_at_predicted_gain":ratio/gain,
            "stat_only_gain_sd_if_independent":ratio*math.hypot(row["multi_stat_W"]/(1e3*multi),row["single_stat_W"]/(1e3*single)),
            "sensing_heat_W_using_2021_absorption_estimate":1000*multi*m["sensing_absorption_estimate_max"]}
    x=d["comparison_2024"]
    h=x["halo_reported_W"]; ou=x["exit_thermal_W"]
    hi,lo=h+x["halo_expanded_W"],h-x["halo_expanded_W"]
    eu,el=ou+x["exit_expanded_W"],ou-x["exit_expanded_W"]
    mu=math.cos(math.radians(x["angle_degrees"]))
    factor=n*2*mu/c
    def budget(eps):
        # Two independent conditional conversions, each within eps:
        # mean incident Q over 14 hits <= H/(1-eps);
        # true mirror force >= 2 n mu H(1-eps)/c.
        qmean_up=hi/(1-eps)
        pin_bound=n*qmean_up-(n-1)*el
        port_bound=2*pin_bound/c
        smin=lo*factor*(1-eps)
        return {"max_incident_from_passivity_W":pin_bound,"max_optical_whole_force_uN":port_bound*1e6,
                "min_measured_mirror_force_uN":smin*1e6,"min_opposing_other_parts_uN":(smin-port_bound)*1e6,
                "min_opposing_other_matter_with_example_medium_allowance_uN":(smin-port_bound*d['example_medium_momentum_flux_factor_upper'])*1e6,
                "min_opposing_fraction_of_sensing_force":1-port_bound/smin,
                "rigorous_sensing_absorption_W_under_assumed_per_hit_bound":n*qmean_up*x["upper_absorbed_per_hit_2024_author_scenario"]}
    unknown=n*h-(n-1)*ou
    schedules={"loss_only_after_last":[h]*n,"loss_only_after_first":[unknown]+[ou]*(n-1)}
    for seq in schedules.values():
        assert all(a>=b for a,b in zip(seq,seq[1:]+[ou]))
        assert math.isclose(sum(seq)/n,h)
    eps=x["assumed_shape_reduction_each_fraction"]
    return {"2021_return":{"gain_from_table1_losses":gain,"power_after_last_before_periscope_over_input":m["sensing_R"]**n*(1-m["return_loss"])**(n-1),
                        "nominal_optical_loss_per_round_trip_ppm":1e6*(1-ret),"table2_ratio_comparisons":rows},
            "2024_momentum":{"local_force_from_nominal_calibration_uN":h*factor*1e6,
                            "incident_upper_exact_central_W":unknown,"unseen_loss_range_central_W":[h-ou,unknown-ou],
                            "rectangular_bounds_baseline":budget(eps),"rectangular_bounds_at_one_percent_gain_tolerance":budget(.01),
                            "expanded_thermal_plateau_readings_W":[el,eu],"opposed_output_differential_force_uN_if_terminal_external":2*ou/c*1e6,
                            "opposed_output_differential_expanded_uN_from_power_only":2*x["exit_expanded_W"]/c*1e6,
                            "whole_differential_uN_if_terminals_on_same_base_and_no_directional_secondary_export":0.,
                            "ppm_optics_expected_ring_loss_W_if_unchanged_since_2021":h*(1-m["sensing_R"]**n*(1-m["return_loss"])**(n-1)),
                            "thermal_photon_recoil_upper_nN_in_2024_sensors_only_assumed_absorption":budget(eps)["rigorous_sensing_absorption_W_under_assumed_per_hit_bound"]/c*1e9}}


def compare(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(compare(v,b[k]) for k,v in a.items())
    if isinstance(a,(list,tuple)):
        return len(a)==len(b) and all(compare(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=1e-12,rel_tol=1e-10)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    r=calculate()
    if args.check:
        assert compare(r,read("independent_results.json"))
        print("3821 published 1/14 gain, passive input bound and opposite support reaction reproduced")
    else:
        (HERE/"independent_results.json").write_text(json.dumps(r,indent=2)+"\n",encoding="utf8")
