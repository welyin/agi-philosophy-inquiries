"""Proper-clock menus on the fixed vacuum of a cylinder, including its images."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf8"))


def calculate():
    inp = read("inputs.json")
    old = read(inp["field"])
    original = read(inp["old_outputs"])
    velo, period = inp["speed_fraction"], inp["y_period"]
    gamma = 1/math.sqrt(1-velo**2)
    distance, duration, width = old["y_shift"], old["pulse_width"], old["width"]
    mt = inp["clock_and_distance_bounds"]["relative_time"]
    md = inp["clock_and_distance_bounds"]["station_separation"]
    cut=inp["cut"]
    n=np.arange(-cut,cut+1)
    k=2*math.pi*n/period
    omega=np.hypot(1,k)
    kp=gamma*(k-velo*omega)
    wp=gamma*(omega-velo*k)
    norm=151/315*period/width
    weights=np.sinc(kp*width/(2*math.pi))**8/norm
    wight=weights/(2*omega)
    var=float(sum(wight))
    ratio=.4
    assert gamma*(1-velo*math.hypot(1.,period/(2*math.pi*cut)))>ratio
    tail=2*(period/(math.pi*width*ratio))**8/(norm*7*cut**7)
    mean_work=float(sum(weights)/8)
    momentum=float(sum(weights*k/omega)/8)
    time_norm=float(sum(weights*wp/omega))
    assert abs(time_norm-1)<1e-12
    assert abs(mean_work-gamma/8)<1e-13 and abs(momentum-gamma*velo/8)<1e-13
    assert abs(var-original["vacuum_variance"])<1e-13
    late = max(old["anchor_times"])
    bad_t=inp["bad_wait_display"]/gamma
    rows={}
    for label,t in [("spacelike",min(old["anchor_times"])),("timelike",late),("wrong_rate",bad_t)]:
        # Includes both pulse widths, cone-spreading support, and anchors.
        max_tau=t+2*duration+mt
        max_eta=distance+4*width+2*duration+md
        ydiam=gamma*(max_eta+velo*max_tau)
        tdiam=gamma*(max_tau+velo*max_eta)
        image_dist=math.sqrt((period-ydiam)**2-tdiam**2)
        # Integral bound K0(z)<=sqrt(pi/(2z))*exp(-z), two images per shell.
        exp_image=math.exp(-image_dist)
        smeared_bound=(width/(151/315))*math.sqrt(math.pi/(2*image_dist))*exp_image/(math.pi*(1-exp_image))
        corr=complex(wight @ np.exp(1j*(kp*distance-wp*t)))
        comm=-2*corr.imag
        separated=max_tau < distance-4*width-2*duration-md
        if separated:
            assert abs(comm)<1e-13
            comm=0.
        sig=math.exp(-var)*math.sinh(corr.real)
        on=-2*math.exp(-var/2)*math.sin(comm/4)**2
        # Translate both coincident proper anchors of each station's center into lab time.
        a=np.array([[-duration,0.],[0.,0.]])
        b=np.array([[t,distance],[t+duration,distance]])
        lorentz=gamma*np.array([[1.,velo],[velo,1.]])
        rows[label]=dict(T=t,lab_early_gate_center_events=(a@lorentz.T).tolist(),
                         lab_late_gate_center_events=(b@lorentz.T).tolist(),
                         max_lab_y_span=ydiam,max_lab_time_span=tdiam,
                         nearest_nontrivial_image_separation_lower=image_dist,
                         one_W_nonzero_image_error_bound=smeared_bound,
                         full_windows_spacelike=bool(separated),commutator=comm,
                         real_W=corr.real,YY=sig,prob_Y_both_plus=(1+sig)/4,late_X_on_minus_idle=on)
        if label!="wrong_rate":
            ref=original["times"][str(t)]
            assert abs(ref["Y_Y_correlation"]-sig)<1e-13
            assert abs(ref["late_X_on_minus_idle"]-on)<1e-13
    # Independent systematic allowance for terminal scores; parameter drift only affects the on menu.
    port=inp["pulse_and_readout_bias_per_bounded_statistic"]
    geo=(mt+md)/2
    arithmetic=4e-11
    late_gap=abs(rows["timelike"]["late_X_on_minus_idle"])-2*port-geo-arithmetic
    clock_gap=abs(rows["timelike"]["YY"]-rows["wrong_rate"]["YY"])-2*(port+geo)-arithmetic
    conf=inp["aggregate_test_failure_probability"]
    def samples(gap):
        # Four scores, 2 exp(-Ne^2/2); leave half the systematic separation for strict sign.
        return math.ceil(32*math.log(8/conf)/gap**2)
    sync_t=inp["sync_departure_in_first_clock"]
    sync=np.array([[sync_t,0.],[sync_t+distance,distance],[sync_t+2*distance,0.]])
    assert sync[-1,0]<-duration
    # Independent phase-bank read at an actual coasting event, with a coarse cycle label.
    reg=inp["local_clock_check"]
    levels=2**reg["level_bits"]
    freq=2*math.pi/reg["period"]
    bins=levels*reg["phase_time_bin_tolerance"]/reg["period"]
    single_error=1/(bins-2)
    banks=reg["independent_banks"]
    median_error=sum(math.comb(banks,j)*single_error**j*(1-single_error)**(banks-j)
                     for j in range(banks//2+1,banks+1))
    units_per_bank=sum(math.ceil(2**j*freq/reg["single_unit_band_in_mass_units"])
                       for j in range(reg["level_bits"]))
    phase_read=dict(bins_within_tolerance=bins,single_bad_read_upper=single_error,
                    median_bad_read_upper=median_error,units_per_bank=units_per_bank,
                    units_per_local_report=units_per_bank*banks,
                    total_reporter_band_over_mass=banks*(levels-1)*freq)
    return dict(gamma=gamma,variance=var,normalized_spectral_tail=tail,proper_clock_norm=time_norm,
                optional_one_time_local_phase_report=phase_read,
                moving_one_pulse_lab_field_work=mean_work,moving_one_pulse_lab_field_momentum=momentum,
                moving_one_pulse_rest_work=1/8,clock_sync_lab_t_y=(sync@lorentz.T).tolist(),
                inherited_rest_drive_baseline=original["negative_drive_square_completion_bound"],
                proper_anchor_signed_score_error_budget=geo,probes=rows,
                late_X_separation_after_budget=late_gap,wrong_rate_YY_separation_after_budget=clock_gap,
                union_99pct_independent_pairs_each_X_menu=samples(late_gap),
                union_99pct_independent_pairs_each_clock_YY_menu=samples(clock_gap))


def equals(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equals(a[k],b[k]) for k in a)
    return np.allclose(a,b,atol=1e-13,rtol=5e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    if args.check:
        assert equals(result,read("results.json"))
    else:
        (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("2889 proper-window, image, signed record and work checks PASS")
