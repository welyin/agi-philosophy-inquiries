"""Finite-depth clocked optical-contact relay with reversible work and actual heat receivers."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True


def contact(cfg):
    spec=importlib.util.spec_from_file_location("registered_contact",HERE/cfg["joint_contact_script"])
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    source=json.loads((HERE/cfg["source_calibration"]).read_bytes())
    labels,h,partners,energy=m.build(2,"hard",source)
    hd=h-h[0,0]*np.eye(len(h))
    e,u=np.linalg.eigh(hd)
    out=u@(np.exp(-1j*cfg["local_optical_time_after_first_layer"]*e)*u[0])
    return labels,hd,energy-energy[0],partners-partners[0],out


def campaign(cfg,J,d,weak):
    L=31; mid=15; b=mid+1
    labels,h,bare,mom,station=contact(cfg)
    psi=np.zeros(L,complex);psi[mid]=1.
    stored=np.zeros(len(h)-1,complex)
    ordinary=math.pi*cfg["angle_over_pi"]; small=math.pi*cfg["weak_angle_over_pi"]
    history=[];pmodel=abs(station[0])**2
    for ix in range(1,d+1):
        if ix>1:
            stored*=np.exp(-1j*np.diag(h)[1:]*(ordinary/J+cfg["guard_time_between_stages"]))
        old=psi.copy()
        for site in range(-15,15):
            if site%2!=(ix-1)%2:continue
            low=mid+site
            a=small if weak and ix==3 and site==2 else ordinary
            cosine,sine=math.cos(a),1j*math.sin(a)
            psi[low]=cosine*old[low]+sine*old[low+1]
            psi[low+1]=sine*old[low]+cosine*old[low+1]
        a=small if weak and ix==3 else ordinary
        pmodel*=math.sin(a)**2
        if ix==1:
            hit=psi[b]*station
            psi[b]=hit[0];stored=hit[1:]
        pr=abs(psi)**2
        pr[b]+=float(np.vdot(stored,stored).real)
        assert abs(pr.sum()-1)<1e-12
        assert np.sum(pr[:mid+1-ix])+np.sum(pr[mid+ix+1:])<1e-24
        history.append(dict(layer=ix,present_at_target=float(pr[mid+d]),
                         all_to_right_of_terminal_cut=float(pr[mid+d:].sum())))
    leftp=math.cos(ordinary)**2*math.sin(ordinary)**(2*(d-1))
    assert abs(pr[mid+d]-pmodel)<1e-13 and abs(pr[mid+1-d]-leftp)<1e-13
    gap=cfg["label_gap"]
    betah,betac=cfg["preparation_betas"]
    nh,nc=[1/(1+math.exp(beta*gap)) for beta in (betah,betac)]
    qin=gap*(nh-nc)
    T=d*ordinary/J+cfg["local_optical_time_after_first_layer"]+d*cfg["guard_time_between_stages"]
    angle_err=cfg["independent_bond_angle_error"]+2*J*cfg["clock_start_or_stop_uncertainty"]
    norm_err=d*angle_err+cfg["independent_contact_norm_error"]*cfg["local_optical_time_after_first_layer"]+2*np.linalg.norm(h,2)*cfg["clock_start_or_stop_uncertainty"]+T*cfg["whole_sector_closed_edge_and_control_error_rate"]
    sampling=math.sqrt(math.log(2*cfg["union_count"]/cfg["joint_failure"])/(2*cfg["shots_per_configuration"]))
    p_hw=2*norm_err+cfg["source_and_number_event_bias"]+sampling
    # Only unwanted cross-group couplings take the ideal state outside the causal set before d.
    p_early=(T*cfg["whole_sector_closed_edge_and_control_error_rate"])**2
    db=cfg["beta_error"]; dg=cfg["thermal_gap_error"]
    # |d n/d(beta*gap)| <= 1/4. Heat in a difference of two local preparations.
    q_hw=dg+(gap+dg)*sum(((gap+dg)*db+beta*dg)/4 for beta in (betah,betac))
    thermal_hw=qin*p_hw+q_hw+cfg["energy_difference_readout_bias"]
    return dict(layers=d,weak_bond=weak,duration=T,arrivals=history,endpoint_probability=pmodel,
                opposite_front_probability=leftp,all_run_equal_prior_spin_error=(1-pmodel)/2,
                receiving_sink_heat=(pmodel*qin),other_sinks_heat=((1-pmodel)*qin),
                hot_sink_energy_loss=qin,energy_output_halfwidth=thermal_hw,probability_halfwidth=p_hw,
                before_arrival_physical_leak_prob_upper=p_early,per_call_vector_error_upper=norm_err,
                maximum_classical_cleanup_records=L+len(labels)-1,
                optical_controller_mean_draw=float(np.sum(abs(station)**2*np.sum(bare,axis=1))*math.sin(ordinary)**2),
                recoil_support_mean_kick=float(abs(station)**2@mom[:,3]*math.sin(ordinary)**2))


def calculate(cfg):
    prior=json.loads((HERE/cfg["previous_rail"]).read_bytes())
    geom=json.loads((HERE.parent/"../archive_2915_2952/2952"/"inputs.json").read_bytes())
    assert prior["half_length"]==15 and geom["s"]==.08
    J=.1*math.exp(-2*(math.sqrt(math.cosh(2*geom["s"]))-1))
    cases={str(d):campaign(cfg,J,d,False) for d in cfg["lengths"]}
    weak=campaign(cfg,J,cfg["angle_holdout"]["length"],True)
    regular=cases["5"]
    assert abs(weak["endpoint_probability"]/regular["endpoint_probability"]-1/3)<1e-13
    assert regular["receiving_sink_heat"]-regular["energy_output_halfwidth"]>weak["receiving_sink_heat"]+weak["energy_output_halfwidth"]
    assert cfg["guard_time_between_stages"]>2*cfg["clock_start_or_stop_uncertainty"]
    return dict(hopping=J,baseline=cases,one_shorter_pulse=weak)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    else:assert math.isclose(a,b,rel_tol=1e-10,abs_tol=3e-13),(a,b)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    choice=ap.add_mutually_exclusive_group(required=True)
    choice.add_argument("--write",action="store_true")
    choice.add_argument("--check",action="store_true")
    args=ap.parse_args();data=calculate(json.loads((HERE/"inputs.json").read_bytes()))
    file=HERE/"results.json"
    if args.write:
        file.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    else:
        compare(data,json.loads(file.read_bytes()))
        print("2957: finite-layer causal reach, original docking, spin-channel and heat receiver verified")
