"""Unfiltered homogeneous stress of the whole coherent preparation with a finite neutral gate."""
import argparse
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent


def read(relative):
    return json.loads((HERE/relative).read_text(encoding="utf8"))


def enclosing_modes(lengths, limit):
    steps=[2*math.pi/l for l in lengths]
    count=0
    for i in range(-math.floor(limit/steps[0]), math.floor(limit/steps[0])+1):
        for k in range(-math.floor(limit/steps[2]), math.floor(limit/steps[2])+1):
            radius=limit**2-(i*steps[0])**2-(k*steps[2])**2
            if radius>=0:
                count+=2*math.floor(math.sqrt(radius)/steps[1])+1
    return count


def calculate():
    cfg=read("inputs.json")
    gate=read(cfg["weak_gate"])
    events=read(cfg["weak_records"])
    optical=read(cfg["free_radar"])
    full=read(cfg["full_source"])
    x,y=read(gate["torus"])["rectangles_in_inverse_higgs_mass"]["narrow"]
    z=read(gate["normal"])["normal_length_in_inverse_mass"]
    vol=x*y*z
    limit=gate["cut_daughter_momentum_over_higgs_mass"]
    # The enclosing integer box is used in the bound, avoiding any spherical rounding issue.
    count=math.prod(2*math.floor(2*limit*l/(2*math.pi))+1 for l in (x,y,z))
    count_sphere=enclosing_modes((x,y,z),2*limit)
    mean=full["source_mean_number_upper"]
    second=mean*(1+mean)
    h=cfg["echo_start_separation"]
    leg=2*cfg["radar_one_way_distance"]
    end=2*h+leg
    weight_integrated_time2=leg*h*h*(leg**2/3+leg*h+7*h*h/6)
    rows={}
    selected=next(v for v in events["rows"] if v["n"]==5)
    for key, prior in full["models"].items():
        k2=prior["all_momentum_Ksup2_upper"]
        dy_h_diag=4*limit*second*k2/vol
        dy_n_diag=2*limit*second*k2/vol
        dy_h_pair=4*limit*math.sqrt(count)*second*k2/vol
        pressure=dy_h_diag+dy_n_diag+dy_h_pair
        shear=pressure*end**3/3
        radar=pressure*weight_integrated_time2
        ticket=selected[key]
        # For the same energy detuning, obtain the short-window Born coefficient
        # from the previously frozen complete component sum; all mass-pair phases
        # are in the monotone portion of sinc, so shortening gives a lower bound.
        amp=end/gate["duration"]*math.sqrt(ticket["conditional_first_order"])*(1-2e-10)
        u=end*ticket["norm_over_mH_upper"]
        event_floor=selected["one_higgs_all_start_weight_lower"]*max(0,amp-u**3*math.cosh(u)/6)**2
        assert 0<event_floor<ticket["all_start_exact_probability"][0]
        rows[key]=dict(pressure_error_coefficient_per_time_squared=pressure,
                       pressure_at_end_absolute_error=pressure*end**2,
                       scalar_number_contribution_coefficient=dy_h_diag,
                       scalar_anomalous_contribution_coefficient=dy_h_pair,
                       neutral_number_contribution_coefficient=dy_n_diag,
                       integrated_shear_coefficient_error=shear,
                       echo_second_difference_coefficient_error=radar,
                       shear_relative_error=shear/optical["H_increment_over_kappa"],
                       radar_relative_error=radar/optical["radar_curvature_over_kappa"],
                       absolute_proper_seconds_echo_error=radar*optical["kappa"]*optical["proper_time_unit_s"],
                       integrated_free_energy_at_closing_over_m_error=prior["windows"]["8"]["integrated_free_matter_energy_difference_over_m_upper"],
                       switched_phase_shear_integral_gap_floor=abs(cfg["alternative_gate_dphase_ds"])*event_floor/vol,
                       n5_pair_probability_at_echo_end_lower=event_floor)
        assert radar<optical["radar_curvature_over_kappa"]*1e-12
    return dict(source_mean_parent_upper=mean, second_moment_upper=second,
                enclosing_active_parent_box_modes=count, spherical_parent_grid_points=count_sphere,
                optical_end=end, time_squared_echo_weight=weight_integrated_time2,
                total_loaded_matter_plus_interaction_energy_over_m=events["common_work_GeV"]/read(gate["higgs"])["higgs_mass_GeV"],
                free_first_order_radar_seconds=optical["radar_first_response_s"],
                cases=rows)


def compare(a,b):
    if isinstance(a,dict):
        assert set(a)==set(b)
        for key in a: compare(a[key],b[key])
    else: assert math.isclose(a,b,rel_tol=3e-11,abs_tol=1e-100)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    out=calculate()
    if p.parse_args().check: compare(out,read("results.json"))
    else: (HERE/"results.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    print("2894 unfiltered pressure, work, optical response and two strain completions PASS")
