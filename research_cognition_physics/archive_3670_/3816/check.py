"""Spin sorting, use and return on the same six-cell thermal contact."""
import argparse
import itertools
import json
import math
from pathlib import Path

BASE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def inventory(q,a,count,eps):
    d=q*q*(1-q)*(1-2*eps)
    pair={(0,0):(1-q)**2,(1,1):q*q,(0,1):q*(1-q)+d,(1,0):q*(1-q)-d}
    dist={}
    for p,r in itertools.product(pair,repeat=2):
        for w in (0,1):
            dist[(*p,*r,w)]=pair[p]*pair[r]*(q if w else 1-q)
    load=0.
    axis=(-1,1,-1,1)
    for j in range(count):
        nxt={}
        for state,weight in dist.items():
            nxt[state]=nxt.get(state,0)+(1-a)*weight
            for i,sign in enumerate(axis):
                p=weight*a/4
                load+=p*sign*(state[i]-state[-1])
                z=list(state)
                z[i],z[-1]=z[-1],z[i]
                key=tuple(z)
                nxt[key]=nxt.get(key,0)+p
        dist=nxt
    left=sum(w*sum(z[i]*s for i,s in enumerate(axis)) for z,w in dist.items())
    assert abs(sum(dist.values())-1)<1e-13
    assert abs(left-4*d*(1-a/4)**count)<1e-13
    assert abs(-4*d+load+left)<1e-13
    return {"q_L":q-d,"q_R":q+d,"sort_impulse_hbar":-4*d,"load_impulse_hbar":load,
            "remaining_donor_spin_bias_hbar":left,"net_gate_impulse_hbar":-4*d+load}


def calc():
    cfg=read(BASE/"inputs.json")
    src_path=BASE/cfg["source"]
    src=read(src_path)
    torsion=read(BASE/cfg["torsion"])
    stage=read(src_path.parent/src["mechanics"])
    net=read(src_path.parent/src["base"])
    f=read(src_path.parent/src["gap"])["marker_gap_Hz"]
    force_ledger=read((BASE/cfg["torsion"]).parent/torsion["thermal_ledger"])
    q=1/(1+math.exp(net["Planck_Js"]*f/(net["Boltzmann_J_per_K"]*stage["temperature_K"])))
    a=-math.expm1(-stage["recovery_rate_s"]*force_ledger["slot_s"])
    inv={str(e):inventory(q,a,force_ledger["number_slots"],e) for e in (0.,.01)}
    old=read(BASE/cfg["original_preparation"])
    assert abs(inv["0.0"]["q_L"]-old["left_right_output"][0])<1e-9
    assert abs(inv["0.0"]["q_R"]-old["left_right_output"][1])<1e-9
    om=2*math.pi*stage["mechanical_frequency_Hz"]
    c=om/(2*stage["mechanical_Q"])
    wd=math.sqrt(om**2-c*c)
    T=2*math.pi/wd
    w=torsion["contact_pulse_s"]/2+torsion["pulse_time_error_s"]
    stage_radius=torsion["stage_radius_m"]
    inertia=stage["mechanical_mass_kg"]*stage_radius**2
    hb=net["Planck_Js"]/(2*math.pi)
    def coeff(start):
        t=T-start
        decay=math.exp(-c*t)
        v=math.cos(wd*t)-c/wd*math.sin(wd*t)
        dv=-wd*math.sin(wd*t)-c*math.cos(wd*t)-c*v
        change=decay*abs(dv)*w+math.hypot(1,c/wd)*(wd**2+c*c)*w**2/2
        return decay*v,change
    load=[t*1e-9 for t in cfg["load_times_ns"]]
    sort=[t*1e-9 for t in cfg["sort_times_ns"]]
    assert max(load)+w<T and sort[1]+w<min(load)-w
    programs={}
    for mount in ("shaft","base"):
        arm={}
        for s0 in sort:
            receipts=[[-2,1,1,0],[-2,0,1,1]]
            if mount=="base":
                receipts=[[0,*v[1:]] for v in receipts]
            times=[s0,*load]
            ks=[coeff(t) for t in times]
            centers=[sum(p*k[0] for p,k in zip(v,ks)) for v in receipts]
            nominal=(1-q)*centers[0]+q*centers[1]
            norm=[2 if mount=="shaft" else 0,1,1,1]
            gate=sum(n*torsion["bulk_pulse_area_max_rad"]*k[1] for n,k in zip(norm,ks))
            receipt=sum(abs(k[0])*cfg["signed_receipt_error_hbar_per_gate"] for n,k in zip(norm,ks) if n)
            half=gate+receipt
            arm[str(round(s0*1e9))]={"work_initial_0_or_1_nominal_hbar":centers,
                                     "thermal_average_hbar":nominal,"timing_enclosure_halfwidth_hbar":gate,
                                     "receipt_enclosure_halfwidth_hbar":receipt,
                                     "unknown_work_occupancy_interval_hbar":[min(centers)-half,max(centers)+half]}
        early,late=(arm[str(round(t*1e9))] for t in sort)
        e=early["unknown_work_occupancy_interval_hbar"]
        l=late["unknown_work_occupancy_interval_hbar"]
        bias=cfg["additional_differential_bias_hbar"]
        arm["late_minus_early_nominal_hbar"]=late["thermal_average_hbar"]-early["thermal_average_hbar"]
        arm["late_minus_early_interval_hbar"]=[l[0]-e[1]-bias,l[1]-e[0]+bias]
        programs[mount]=arm
    gap=programs["shaft"]["late_minus_early_interval_hbar"][0]-programs["base"]["late_minus_early_interval_hbar"][1]
    assert gap>0
    kt=net["Boltzmann_J_per_K"]*stage["temperature_K"]
    thermal=math.sqrt(inertia*kt*(-math.expm1(-2*c*T)))/hb
    sd=thermal+(1+math.exp(-c*T))*torsion["each_meter_rms_hbar"]+5*math.pi/2*math.hypot(1,c/wd)
    threshold=gap/2
    N=math.ceil(2*sd**2/(torsion["probability_error_target"]*threshold**2))
    refprob=.99*(q-src["q_half_error"])**2*(1-(q-src["q_half_error"]))
    hold=max(load)-min(sort)+2*w
    g=cfg["electron_effective_g_example"]
    # Example isotropic radial oscillator, orbital mass m_e and specified effective g=2.
    cyclotron=2*f/g
    trap=cfg["donor_radial_trap_Hz_example"]
    transverse=math.hypot(trap,cyclotron/2)
    gap_min=transverse-cyclotron/2
    excited_bound=sum(math.exp(-net['Planck_Js']*freq/kt) for freq in
                      [gap_min,transverse+cyclotron/2,cfg['donor_longitudinal_trap_Hz_example']])
    elapsed=T+stage["read_latch_s"]+read((BASE/cfg["torsion"]).parent/"../3775/inputs.json")["gate_time_s"]
    split=read(BASE/cfg["original_split"])
    compilation=read(BASE/cfg["electronic_compiler"])
    gate_count=cfg['serial_cz_in_published_workspace_construction']
    assert elapsed<split["hold_s"]
    return {"zeeman":{"gap_Hz":f,"effective_g_example":g,"abs_field_T":f/(cfg["mu_B_over_h_Hz_T"]*g),
                      "energy_gap_error_Hz_per_uT":g*cfg["mu_B_over_h_Hz_T"]*1e-6,
                      "minimum_field_gradient_T_per_m_on_80nm_path":2*f/(cfg["mu_B_over_h_Hz_T"]*g*80e-9),
                      "unconfined_cyclotron_Hz":cyclotron,"confined_lower_radial_gap_Hz":gap_min,
                      "harmonic_dot_thermal_orbital_excitation_upper":excited_bound,
                      "radial_ground_length_m":math.sqrt(hb/(2*math.pi*cfg['donor_orbital_mass_kg_example']*transverse))},
            "hardware_checks":{"3815_serial_CZ_only_duration_ns":1e9*gate_count/(2*compilation['conditional_rate_example_Hz']),
                "serial_CZ_rate_min_Hz_to_fit_new_sorter_width":gate_count/(2*torsion['contact_pulse_s']),
                "residual_rail_weighted_field_T_if_full_original_phase_budget_reserved":split['total_local_angle_halfwidth_rad']/(math.pi*g*cfg['mu_B_over_h_Hz_T']*elapsed)},
            "inventory_20_load_slots":inv,"programs":programs,"differential_gap_after_errors_hbar":gap,
            "probability_initially_ready_clean":q*q*(1-q),"probability_initially_ready_floor_1pct_flag":refprob,
            "strob_bath_noise_rms_hbar":thermal,"strob_total_noise_rms_bound_hbar":sd,
            "sufficient_independent_eligible_trials_per_delay_for_single_5pct_decision":N,
            "mean_split_preparations_per_delay_at_eligibility_floor":N/refprob,
            "longest_storage_ns":hold*1e9,
            "off_rate_upper_s_for_example_single_register_defect":-math.log1p(-cfg["memory_failure_example"])/hold,
            "unisolated_original_thermal_memory_fraction":math.exp(-stage["recovery_rate_s"]*hold),
            "full_program_with_rail_partner_analysis_ns":elapsed*1e9}


def equal(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(equal(v,y[k]) for k,v in x.items())
    if isinstance(x,(list,tuple)):
        return len(x)==len(y) and all(equal(a,b) for a,b in zip(x,y))
    return math.isclose(x,y,rel_tol=2e-9,abs_tol=2e-45)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    x=calc()
    if args.check:
        assert equal(x,read(BASE/"results.json"))
        print("3816 comparator recoil, finite inventory and delayed mechanical read reproduced")
    else:
        (BASE/"results.json").write_text(json.dumps(x,indent=2)+"\n",encoding="utf8")
