"""Hold out the sign of a finite microwave bank response at nonzero link background."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
PLANCK=6.62607015e-34


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def evolve(h,t):
    e,v=np.linalg.eigh(h)
    return (v*np.exp(-2j*math.pi*t*e))@v.conj().T


def direct(k,left,right,t,eta,direct_lr=0.,dephased=False):
    h=np.array([[0.,k/2,k/2],[k/2,left,direct_lr],[k/2,direct_lr,right]])
    u=evolve(h,t)
    bright=np.array([0,1,1])/math.sqrt(2)
    dark=np.array([0,1,-1])/math.sqrt(2)
    rb,rd=[float(abs((u@v)[0])**2) for v in [bright,dark]]
    rb,rd=[0. if x<1e-14 else 1. if abs(1-x)<1e-14 else x for x in (rb,rd)]
    if dephased:
        rb=rd=(rb+rd)/2
    gain,loss=eta*(1-rd)/2,eta*(1-rb)/2
    return {"bright_to_center":rb,"dark_to_center":rd,"bank_gain_probability":gain,
            "bank_loss_probability":loss,"net_photons":gain-loss,"total_event_probability":gain+loss}


def isolated(k,offset,t):
    f=math.hypot(k,offset)
    return (k/f)**2*math.sin(math.pi*f*t)**2


def run(cfg):
    old=read(HERE/cfg["previous_inputs"])
    k=old["uniform_zero_mass_exchange_hz_design_from_fig1c"]
    gap=PLANCK*old["vacuum_clock_gap_hz"]
    n=old["proposed_microwave_bank_initial_photons"]
    eta=math.sin(math.pi*math.sqrt(n)/(math.sqrt(n)+math.sqrt(n+1)))**2
    t=cfg["holdout_analyzer_time_kappa"]/k
    b=cfg["design_source_amplitude_over_kappa"]*k
    g=k/math.sqrt(2)
    w=math.hypot(g,b)
    theta=2*math.pi*t*w
    states=np.array([[1,0,1,0,1],[0,2,0,0,1],[1,0,0,2,0]])
    x=np.arange(5)
    v=(b/2)*np.sin(math.pi*x/2)
    ac=states@v
    assert np.allclose(ac-ac[0],[0.,b,-b])
    assert np.array_equal(states@x,[6,6,6])
    for word in states:
        link=word[1::2]//2
        assert np.all(word[::2]+np.r_[0,link]+np.r_[link,0]==1)
    zero=direct(k,0.,0.,t,eta)
    alt=direct(k,b,-b,t,eta)
    common=direct(k,b,b,t,eta)
    assert np.isclose(alt["bright_to_center"],(g/w*math.sin(theta))**2)
    assert np.isclose(alt["dark_to_center"],(g*b/w**2*(1-math.cos(theta)))**2)
    common_r=(g/math.hypot(g,b/2)*math.sin(2*math.pi*t*math.hypot(g,b/2)))**2
    assert np.isclose(common_r,common["bright_to_center"]) and common["dark_to_center"]<1e-20
    for time in np.linspace(0,0.15,51):
        assert isolated(k,b,time)==isolated(k,-b,time)
        assert abs(direct(k,b,-b,time,eta,dephased=True)["net_photons"])<1e-12
    hidden=cfg["direct_exchange_counterexample_u_over_b"]*b
    extra=direct(k,b,-b,t,eta,hidden)
    # Independent sine-quadrature one-body read discriminates a real direct L-R hop.
    h=np.array([[0.,k/2,k/2],[k/2,b,hidden],[k/2,hidden,-b]])
    psi=np.array([0,1,1j])/math.sqrt(2)
    slope=2*np.real(psi[1].conjugate()*(-2j*math.pi*h@psi)[1])
    assert math.isclose(slope,2*math.pi*hidden,rel_tol=1e-13)
    pilot=cfg["phase_pilot"]
    pilot_t=pilot["time_s"]
    u=evolve(h,pilot_t)
    two_means=[float(abs((u@wave)[1])**2) for wave in [psi,psi.conjugate()]]
    measured_slope=(two_means[0]-two_means[1])/(2*pilot_t)
    curvature=(4*math.pi*(g+abs(b)+abs(hidden)))**3*pilot_t**2/6
    pilot_error=curvature+pilot["absolute_error_each_population"]/pilot_t
    assert abs(slope-measured_slope)<=curvature and 2*pilot_error<abs(slope)
    e=cfg["design_errors"]
    max_norm=(b+math.sqrt(b*b+4*g*g))/2
    evolution=2*math.pi*t*((1+e["analyzer_time_relative"])*(g*e["each_edge_amplitude_relative"]
              +e["diagonal_Hz_radius_after_common_shift"])+e["analyzer_time_relative"]*max_norm)
    error=2*(evolution+sum(e[x] for x in ["tagged_input_trace_distance",
          "integrated_unwanted_block_and_relative_phase","center_trigger_error",
          "bank_contact_transition_probability_error","bank_preparation_and_three_bin_read_error"]))
    separation=common["net_photons"]-alt["net_photons"]-2*error
    assert separation>0 and alt["net_photons"]+error<0<common["net_photons"]-error
    return {"settings":{"alternate_b_Hz":b,"load_time_ms":1000*t,"ideal_bank_flip":eta},
            "same_analyzer_time_zero":zero,"alternating":alt,"common_mode":common,"hidden_hop":extra,
            "energy_net_J":{"alternating":gap*alt["net_photons"],"common":gap*common["net_photons"],
                            "zero_same_time":gap*zero["net_photons"]},
            "hidden_hop_Hz":hidden,"signed_initial_P_L_slope_per_second":slope,
            "extra_signed_pilot":{"two_left_populations":two_means,"finite_slope_per_s":measured_slope,
              "max_curvature_error_per_s":curvature,"total_slope_error_per_s":pilot_error},
            "signed_read_error":{"unitary_distance":evolution,"per_candidate_net_error":error,
              "alternating_upper":alt["net_photons"]+error,"common_lower":common["net_photons"]-error,
              "gap":separation,"independent_starts_per_candidate":math.ceil(8*math.log(1/e["simple_hypothesis_error"])/separation**2)}}


def clean(v):
    if isinstance(v,dict):
        return {key:clean(val) for key,val in v.items()}
    return float(format(v,".12g")) if isinstance(v,float) else v


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-29)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=clean(run(read(HERE/"inputs.json")))
    path=HERE/"results.json"
    if args.check:
        assert same(result,read(path))
        print("3856 Gauss sector, signed background, common shift, hidden hop and all-start bound checked")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
