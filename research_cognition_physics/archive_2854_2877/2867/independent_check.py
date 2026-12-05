"""Explicit lattice cuts and bright-subspace checks for the two charge pointers."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def field_energy(flux, lam):
    return lam * sum(f*(f-3) for f in flux)

def cut_fluxes(deposit, i, j):
    # Sites inside inner cut, between cuts, and outside outer cut.
    # Immobile compensations initially neutralize the two electrons.
    charges = [deposit-3*i, 3*i-3*j, -deposit+3*j]
    assert sum(charges)==0
    return [sum(charges[:k]) for k in (1,2)]

def split_gaps(q, lam):
    rest = field_energy(cut_fluxes(q,0,0),lam)
    table = [[field_energy(cut_fluxes(q,i,j),lam)-rest for j in (0,1)] for i in (0,1)]
    assert math.isclose(table[1][1],table[0][1]+table[1][0],abs_tol=1e-30)
    return table

def common_triplet(hop, delta):
    # On one link the terminal double intrusion carries a penalty,
    # even when either single transition is resonant.
    k = math.sqrt(2)
    scaled_time = math.pi/2
    eps = hop / delta
    leading_amplitude = k*eps*abs(math.sin(k*scaled_time))
    # Integrate the fast double occupancy amplitude by parts twice.
    # With the initial state |00>, ||H psi||=sqrt(2)g for all t.
    # Thus |psi_11|<=2 sqrt(2) eps, |B'|<=2, |B''|<=8 here and below.
    # ||(psi0,B)-(cos(kt),-i sin(kt))||<=4 t eps.
    remainder = k*(4*scaled_time+4+8*scaled_time)*eps**2
    return {"uniform_p11_cap":8*eps**2,
            "nominal_p11_interval":[max(0,leading_amplitude-remainder)**2,(leading_amplitude+remainder)**2]}

def row(cfg, cap_budget, colour_upper, hop, time_uncertainty, detuning, hbar):
    residual = cfg["live_detuning_bound_over_g"] * hop
    empty_gap = detuning - residual
    gap = math.hypot(empty_gap,2*hop)
    H=np.array([[0,hop],[hop,empty_gap]])
    eig,v=np.linalg.eigh(H)
    amplitude_coeffs=v[0,:]*v[1,:]
    amplitude=abs(amplitude_coeffs[1]-amplitude_coeffs[0])
    u=amplitude**2
    assert math.isclose(u, (2*hop/gap)**2,rel_tol=1e-13)
    nominal=math.pi*hbar/(2*hop)
    clock_angle=hop*time_uncertainty/hbar
    known_incorrect=cfg["local_false_positive_given_out"]
    missed=cfg["local_false_negative_given_in"]
    # Allow arbitrary empty dwell before the positron has really arrived.
    r=residual/(2*hop)
    phase=clock_angle+(math.pi/2+clock_angle)*(math.sqrt(1+r*r)-1)
    transition=math.cos(phase)/math.sqrt(1+r*r)
    remaining=math.sqrt(1-transition*transition)
    true_per=(math.sqrt(1-u)*transition-math.sqrt(u)*remaining)**2*(1-missed)
    dark_per=u+(1-u)*known_incorrect
    dark=colour_upper*dark_per**2
    probability_slack=math.sqrt(cap_budget/colour_upper)-dark_per
    # Fictitious independent extra thermal wrong loads on the two arms.
    q=1e-27
    thermo_bound=colour_upper*(dark_per+q)**2
    illustrative_T=detuning/math.log((1-q)/q)
    return {"arbitrary_wait_empty_probability":u,"true_double_if_independent_read_noise":true_per**2,
            "true_double_if_only_noise_marginals":max(0,2*true_per-1),
            "read_after_s":nominal,"budgeted_local_false_probability_extra":probability_slack,
            "all_attempts_empty_probability":dark,"remaining_quota":cap_budget-dark,
            "allowed_all_starts_with_extra_incoherent_1e_27":thermo_bound,
            "one_idle_two_level_T_for_1e_27_GeV":illustrative_T,
            "correlated_dark_at_same_local_marginal":colour_upper*dark_per,
            "common_edge_true":common_triplet(hop,detuning),
            "lossless_same_detuning_bound_for_99_percent_double":2*hop*math.sqrt(1/math.sqrt(.99)-1)}

def calculate():
    cfg=read(HERE/"inputs.json")
    trap=read(HERE/cfg["trap"])
    colour=read(HERE/cfg["colour"])
    relay=read(HERE/cfg["relay"])
    joint=read(HERE/cfg["joint"])
    lam=trap["lambda"]
    empty=split_gaps(0,lam)
    full=split_gaps(3,lam)
    joined=[field_energy([3-3*n],lam) for n in range(3)]
    assert joined[0]==joined[1] and joined[2]>0 and full[1][1]==0
    cap=colour["one_way_all_trials_probability_interval"][1]+relay["preparation_instrument_half_diamond_error"]
    quota=joint["rescaled_background"]
    rows={}
    for name, ratio, dt in (("fast",1,cfg["original_sample_error_s"]),
                            ("slow",cfg["slow_hop_ratio"],cfg["slow_sample_error_s"])):
        rows[name]=row(cfg,quota,cap,trap["g"]*ratio,dt,empty[0][1],trap["hbar_GeV_s"])
        assert rows[name]["remaining_quota"]>0 and rows[name]["correlated_dark_at_same_local_marginal"]>quota
    old=read(HERE.parent/"2864/independent_results.json")
    pupil=old["physical_pupil"]
    p_lo,p_hi=colour["one_way_all_trials_probability_interval"]
    for arm in rows.values():
        contracts={}
        for flight in ("1","17"):
            base=pupil["window_"+flight]
            # Reconstruct the upstream late cap from the old contrast
            # lower bound with its symmetric two-menu and background errors.
            ideal=base["ideal_contrast_min"]
            prior=base["fully_scaled_signed_margin"]
            bias=(ideal-prior)/2-quota
            late=2*ideal*p_hi/p_lo+bias
            contracts[flight]=prior-(1-arm["true_double_if_only_noise_marginals"])*late
            assert contracts[flight]>0
        arm["joint_positive_contrast_lower"]=contracts
    return {"physical_cut_energy_empty_GeV":empty,"physical_cut_energy_charged_GeV":full,
            "single_cut_charged_GeV":joined,"attenuation_budget":quota,"pointer_arms":rows}

def equal(x,y):
    if isinstance(x,dict):return x.keys()==y.keys() and all(equal(v,y[k]) for k,v in x.items())
    if isinstance(x,list):return len(x)==len(y) and all(equal(i,j) for i,j in zip(x,y))
    return math.isclose(x,y,rel_tol=2e-12,abs_tol=1e-85)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    value=calculate()
    path=HERE/"independent_results.json"
    if args.check:
        assert equal(value,read(path))
    else:
        path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("2867 cut fluxes, bright mode, noisy herald and timing checks passed")
