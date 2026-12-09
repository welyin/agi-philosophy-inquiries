"""Thermal two-tag handoffs, resolved heat tickets and a moving-shell load."""
import argparse
import itertools
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def thermal_p(beta,gap):
    return 1/(1+math.exp(beta*gap))


def source_prob(bit,p):
    return p if bit else 1-p


def joint(p_hot,p_cold,gaps,engaged):
    gin,gout=gaps
    raw=[[0. for _ in range(3)] for _ in range(3)]
    sums={k:0. for k in ("heat_hot","heat_cold","change_clock","recovered_work","mean_cold_ticket")}
    for before,hot,cold in itertools.product(range(2),repeat=3):
        prob=source_prob(before,p_cold)*source_prob(hot,p_hot)*source_prob(cold,p_cold)
        final=cold if engaged else hot
        x,y=hot-before,final-hot
        raw[x+1][y+1]+=prob
        # Inward/outward rest energies cancel on the same trajectory even before averaging.
        heat1,heat2=gin*x,gout*y
        clock=gin*(final-before)
        work=(gin-gout)*(hot-final)
        assert abs(heat1+heat2-clock-work)<1.e-14
        for name,value in zip(sums,(heat1,heat2,clock,work,y)):
            sums[name]+=prob*value
    assert abs(sum(map(sum,raw))-1)<1.e-13
    assert abs(sums["recovered_work"]+(gin-gout)*sums["mean_cold_ticket"])<1.e-15
    return dict(ticket_rows_X_columns_Y=raw,**sums)


def run():
    cfg=read(HERE/"inputs.json")
    shell_path=HERE/cfg["shell"]
    shell=read(shell_path)
    previous=read(shell_path.with_name("results.json"))
    clock=read(shell_path.parent/shell["clock"])
    omega=clock["omega"]
    beta=[math.log(cfg[k])/2 for k in ("proper_beta_hot_times_two_log_argument","proper_beta_cold_times_two_log_argument")]
    strength=cfg["contact_strength"]
    detune=cfg["proper_frequency_mismatch_bound"]
    area=cfg["loaded_pulse_area_error"]
    layouts={}
    for a in (0,1):
        stations=[]
        for station,original in enumerate(previous["endpoint_rows"]):
            t=a*original["positive_tide_eigenvalue"]
            nus=[[math.sqrt(w*w+c*t) for c in (1,1,-2)] for w in omega]
            # Product of oscillator overlaps. F is probability, not amplitude.
            overlap=math.prod((2*math.sqrt(v*z)/(v+z))**.5 for v,z in zip(*nus))
            local=clock["flat_carrier"]+a*original["proper_differential_shift"]
            redshift=original["N_newton"]
            duration=math.pi/(2*strength*overlap)
            d=min(min(v) for v in nus)-detune-1e-12
            # Conserved energy norm on the one-excitation sector; duration also allows area error.
            pulse_max=(math.pi/2+area)/(strength*overlap)
            leakage=(2*strength+2*detune)/d
            amplitude_loss=pulse_max*strength*leakage+area+detune*pulse_max
            error=amplitude_loss**2+leakage**2
            # Hold input state is a diagonal source bit, branch preparation is its own ground.
            stations.append(dict(proper_gap=local,station_gap=local*redshift,population=thermal_p(beta[station],local),
                                 overlap_amplitude=overlap,ground_line_weight=overlap**2,
                                 proper_duration=duration, quantum_label_or_sideband_error_upper=error,
                                 switch_energy_upper_for_diagonal_input=2*strength*math.sqrt(error)))
        ph,pc=[x["population"] for x in stations]
        gaps=[x["station_gap"] for x in stations]
        moving=joint(ph,pc,gaps,True)
        idle=joint(ph,pc,gaps,False)
        assert abs(moving["change_clock"])<1.e-14 and abs(idle["heat_cold"])<1.e-15
        assert math.isclose(moving["recovered_work"],(ph-pc)*(gaps[0]-gaps[1]),abs_tol=1.e-15)
        layouts[str(a)]=dict(stations_inner_outer=stations,thermal_cycle=moving,isolated_return_control=idle)
    double=layouts["1"]["thermal_cycle"]["recovered_work"]-layouts["0"]["thermal_cycle"]["recovered_work"]
    calibrated_approx=.3*previous["positive_recovered_work_difference"]
    eps_y=cfg["signed_cold_ticket_sampling_error"]
    trials=math.ceil(2*math.log(8/cfg["family_failure_four_menus"])/eps_y**2)
    per_gate=max(s["quantum_label_or_sideband_error_upper"] for row in layouts.values() for s in row["stations_inner_outer"])
    control=cfg["intrinsic_resonant_control_error_probability"]
    # Conserve occupation exactly in the hot station. Extra nonconserving errors must be audited.
    # Union bound on two real contacts; incoming Cprev has separate certified preparation.
    raw_error=3*(cfg["cell_population_error"]+control+per_gate)+cfg["end_to_end_joint_record_total_variation"]
    scale=sum(abs(row["stations_inner_outer"][0]["station_gap"]-row["stations_inner_outer"][1]["station_gap"])
              for row in layouts.values())
    source_prediction_error=2*(cfg["cell_population_error"]+3*(control+per_gate))*scale
    ticket_eps=eps_y+2*cfg["end_to_end_joint_record_total_variation"]+2*control
    net_ticket_prediction_error=ticket_eps*scale
    population_eps=2*(cfg["cell_population_error"]+3*(control+per_gate))
    gap_error=sum(abs(row["thermal_cycle"]["mean_cold_ticket"])+max(ticket_eps,population_eps)
                  for row in layouts.values())*cfg["independent_radius_gap_difference_error_per_layout"]
    ramp=2*previous["reset_and_excitation_difference_upper"]
    rest=sum(cfg[n] for n in ("full_net_support_work_and_hysteresis_error","full_net_work_meter_error",
                              "center_and_higher_gravity_total_work_error","redshift_transport_and_parked_payload_error"))
    # Exterior l=0 term is constant in R, even for finite shell mass.
    R0,R1=shell["radii"]
    quadrupole=previous["shell"]["GM"]*(1+shell["radial_fractional_half_thickness"]**2/3)*(R1**2-R0**2)/(5*cfg["parking_radius_min"]**3)
    parked=2*cfg["changed_parked_energy_absolute_sum_per_stroke"]*quadrupole
    assert parked<cfg["redshift_transport_and_parked_payload_error"]
    assert max(source_prediction_error,net_ticket_prediction_error)+gap_error+ramp+rest<abs(double)/2
    return dict(layouts=layouts,mechanical_double_difference=double,constant_population_approximation=calibrated_approx,
                finite_temperature_correction=double-calibrated_approx,
                ticket_cell_systematic_bound=raw_error, menu_trials=trials,
                measured_gap_uncertainty_work=gap_error,finite_radius_transport_bound=ramp,
                full_independent_nonthermal_budget=rest, parked_exterior_net_bound=parked,
                source_population_calibrated_work_halfwidth=source_prediction_error+gap_error+ramp+rest,
                joint_ticket_to_work_halfwidth=net_ticket_prediction_error+gap_error+ramp+rest)


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2.e-10,abs_tol=5.e-16)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=run()
    if args.write:
        with (HERE/"results.json").open("x",encoding="utf8") as stream:
            stream.write(json.dumps(out,indent=2,allow_nan=False)+"\n")
    if args.check or not args.write:
        assert same(out,read(HERE/"results.json"))
    print("Work difference and ticket bound:",out["mechanical_double_difference"],out["joint_ticket_to_work_halfwidth"])
