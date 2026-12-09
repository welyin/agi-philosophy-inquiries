"""Cr-51 fluence, Si response scale, and energy delivered to the older tungstate."""
import argparse
import json
import math
from pathlib import Path


HERE=Path(__file__).resolve().parent
NA=6.02214076e23
U_GEV=.93149410242


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def isotope(qw,z,atomic_mass,e,weak):
    mass=atomic_mass*U_GEV
    egev=e*.001
    tmax=2*egev*egev/(mass+2*egev)
    # Pure coherent vector term; spin-zero kinematic kernel with F(q)=1.
    q=(qw-(1-4*weak[0])*z)
    sigma=weak[1]**2*q*q/(4*math.pi)*weak[2]**2*mass*tmax/2
    return tmax*1e9,sigma


def response(lines,targets,weak):
    totals={k:0. for k in ("all","true_above_10","true_above_14","weak_above_14","energy_eV")}
    endpoints={}
    for label,z,n,mass,atoms in targets:
        ends=[]
        for i,(e,weight) in enumerate(lines):
            tmax,sigma=isotope(n,z,mass,e,weak)
            ends.append(tmax)
            interaction=weight*atoms*sigma
            totals["all"]+=interaction
            for cut in (10,14):
                above=interaction*max(0,1-cut/tmax)**2
                totals[f"true_above_{cut}"]+=above
                if cut==14 and i>=3:
                    totals["weak_above_14"]+=above
            totals["energy_eV"]+=interaction*tmax/3
        endpoints[label]=[min(ends),max(ends)]
    return totals,endpoints


def si_error(mu,y):
    # For this single wafer the likelihood ratio crosses 1 between n=0 and n=1.
    assert 0<mu*(1-y)/(-math.log(y))<1
    return .5*(math.exp(-mu)-math.expm1(-y*mu))


def calculate():
    cfg=read(HERE/"inputs.json")
    prev=read(HERE/cfg["old_es"])
    source=read(HERE/cfg["old_source"])
    lines=prev["line_energy_MeV_and_probability"]
    y=.84231242
    rate=source["v_BNL"][1][0]*1e15
    half=source["half_life_days"]*86400
    decays=rate*math.exp(-3.95*86400*math.log(2)/half)*half/(2*math.log(2))
    g=cfg["geometry"]
    fluence=decays*g["source2_approx_path_cm"]/g["volume_cm3"]
    close=decays/(4*math.pi*25**2)
    weak=(prev["tree_weak_angle_sin_squared"],cfg["weak"]["GF_GeV_inverse2"],
          cfg["weak"]["hbarc_GeV_cm"])
    nums=.35/28.0855*NA
    si=[(f"Si{a}",14,a-14,mass,nums*frac) for a,mass,frac in [
        (28,27.976926535,.92223),(29,28.976494665,.04685),(30,29.9737701,.03092)]]
    s,ends=response(lines,si,weak)
    scenarios={}
    for label,f in (("Ga_mean",fluence),("minimum_25cm_upper",close)):
        all_mu=f*s["all"]
        plateau_mu=f*.6591*s["true_above_14"]
        scenarios[label]={"A_all_unit_efficiency":all_mu,
              "B_all_unit_efficiency":y*all_mu,
              "A_true_above_10_unit_efficiency":f*s["true_above_10"],
              "A_true_above_14_surviving_if_template_valid":plateau_mu,
              "B_true_above_14_surviving_if_template_valid":y*plateau_mu,
              "optimal_equal_prior_error_floor_from_all_signal_events":si_error(all_mu,y)}
    # Natural abundances are illustrative; no isotope assay of this 24 g crystal.
    nuclei=24/261.72*NA
    lw=[]
    for sym,z,stoich,mixture in [
        ("Li",3,2,[(6,.0759),(7,.9241)]),("O",8,4,[(16,.99757),(17,.00038),(18,.00205)]),
        ("W",74,1,[(180,.0012),(182,.2650),(183,.1431),(184,.3064),(186,.2843)])]:
        for a,frac in mixture:
            lw.append((f"{sym}{a}",z,a-z,float(a),nuclei*stoich*frac))
    l,end_l=response(lines,lw,weak)
    max_e=max(v[1] for v in end_l.values())
    assert max_e<210 and max_e<1500
    # A forced additive Gaussian estimate on an independent recoil tag, not an actual trigger.
    leak=.5*math.erfc((1500-max_e)/(math.sqrt(2)*500))
    untagged=.5*math.erfc(1500/(math.sqrt(2)*500))
    def bg_area(amplitude,power):
        return amplitude*(.014**(1-power)-.044**(1-power))/(power-1)
    bg=bg_area(.076,5.02)+bg_area(720.,2.22)
    return {"absolute_source":{"source2_reference_PBq":rate*1e-15,
                   "emissions_in_following_one_half_life":decays,"fluence_Ga_mean_cm2inv":fluence,
                   "fluence_given_every_distance_at_least_25cm_upper":close},
            "Si_wafer":{"mass_g":.35,"nuclei":nums,"endpoint_ranges_eV":ends,
                   "models_by_geometry":scenarios,
                   "weak_group_share_true_above_14":s["weak_above_14"]/s["true_above_14"],
                   "historical_corrected_14_44eV_fit_integral_counts_per_kg_day":bg,
                   "historical_fit_equivalent_corrected_total_over_source_window":bg*.00035*half/86400},
            "3726_tungstate_if_moved":{"mass_g":24,"max_recoil_eV_approx_amu":max_e,
                "selected_endpoint_ranges_eV":{key:end_l[key] for key in ("Li6","Li7","O16","W184")},
                "ideal_marked_all_recoils_Ga_mean":l["all"]*fluence,
                "A_CEvNS_mean_energy_eV_assuming_all_stopped_Ga_mean":l["energy_eV"]*fluence,
                "B_CEvNS_mean_energy_eV_assuming_all_stopped_Ga_mean":y*l["energy_eV"]*fluence,
                "A_average_power_W_for_fixed_source_window":
                        l["energy_eV"]*fluence*1.602176634e-19/half,
                "forced_independent_gaussian_at_max_recoil_1p5keV_tail":leak,
                "forced_independent_gaussian_at_zero_1p5keV_tail":untagged}}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=2e-12,abs_tol=1e-45),(a,b)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--write",action="store_true")
    group.add_argument("--check",action="store_true")
    args=p.parse_args()
    path=HERE/"independent_results.json"
    result=calculate()
    if args.write:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    else:
        compare(result,read(path))
        print("3729 independent Si exposure, Poisson bound, and LWO heat checks passed")
