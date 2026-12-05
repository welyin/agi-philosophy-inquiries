"""Rebuild published count-ratio summaries and independently test longitudinal closure."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def momentum(kinetic, mass):
    return math.sqrt(kinetic * (kinetic + 2*mass))


def longitudinal_drop(kinetic, loss, mass):
    # Rationalized difference; both momenta are expressed in eV/c.
    return loss * (2*(kinetic+mass)-loss) / (momentum(kinetic,mass)+momentum(kinetic-loss,mass))


def exact_event(t, loss, photon, mu, ai, af, mass):
    pi = momentum(t,mass)
    pf = momentum(t-loss,mass)
    drop = longitudinal_drop(t,loss,mass)
    residual = drop - 2*pi*math.sin(ai/2)**2 + 2*pf*math.sin(af/2)**2 - photon*mu
    return residual, residual-(loss-photon)


def finite_bounds(gates, hc, mass, reverse):
    tlo,thi = gates["T_eV"]
    llo,lhi = gates["electron_loss_eV"]
    wave_lo,wave_hi = gates["photon_nm"]
    elo,ehi = hc/wave_hi,hc/wave_lo
    mlo,mhi = gates["abs_cos_theta"]
    angle = gates["max_input_output_e_angle_urad"]*1e-6
    edge = 2*momentum(thi,mass)*math.sin(angle/2)**2
    signed = (-mhi,-mlo) if reverse else (mlo,mhi)
    r0,r1=longitudinal_drop(thi,llo,mass),longitudinal_drop(tlo,lhi,mass)
    photon_z=[-e*z for e,z in itertools.product((elo,ehi),signed)]
    light=[e*(1-z) for e,z in itertools.product((elo,ehi),signed)]
    moment=[r0+min(photon_z)-edge,r1+max(photon_z)+edge]
    deficit=[r0-llo+min(light)-edge,r1-lhi+max(light)+edge]
    for t,loss,e,z,ai,af in itertools.product((tlo,thi),(llo,lhi),(elo,ehi),signed,(0,angle),(0,angle)):
        q,d=exact_event(t,loss,e,z,ai,af,mass)
        assert moment[0]-1e-13<=q<=moment[1]+1e-13 and deficit[0]-1e-13<=d<=deficit[1]+1e-13
    return {"residual_pz_eV_c":moment,"cPz_minus_residual_energy_eV":deficit}


def run():
    x=json.loads((HERE/"inputs.json").read_bytes())
    reported=x["reported"]
    m=x["vacuum_kinematics"]["electron_rest_energy_eV"]
    hc=x["vacuum_kinematics"]["hc_eV_nm"]
    t=reported["incident_kinetic_eV"]
    beta=momentum(t,m)/(t+m)
    car=reported["CAR_best_Eelectron_2p5_3p5_no_photon_filter"]
    purity=car/(1+car)
    point=x["proposed_point"]
    e=hc/point["photon_nm"]
    s=point["sin_theta_abs"]
    mu=math.sqrt(1-s*s)
    af=math.asin(e*s/momentum(t-e,m))
    forward,d1=exact_event(t,e,e,mu,0,af,m)
    backward,d2=exact_event(t,e,e,-mu,0,af,m)
    assert math.isclose(backward-forward,2*e*mu)
    assert math.isclose(d1,forward) and math.isclose(d2,backward)
    # Cross-check exact expression in an independent high precision calculation.
    from decimal import Decimal as D, localcontext
    with localcontext() as context:
        context.prec=50
        td,md,ed=(D(str(v)) for v in (t,m,e))
        def pdec(a):
            return (a*(a+2*md)).sqrt()
        high=pdec(td)-(pdec(td-ed)**2-(ed*D(str(s)))**2).sqrt()-ed*D(str(mu))
        assert abs(forward-float(high))<1e-12
    gates=x["proposed_verified_true_gates"]
    a,b=[finite_bounds(gates,hc,m,inverse) for inverse in (False,True)]
    # The sign of the momentum and the positive light-cone deficit have different requirements.
    assert b["residual_pz_eV_c"][0]>a["residual_pz_eV_c"][1]
    assert b["cPz_minus_residual_energy_eV"][0]>a["cPz_minus_residual_energy_eV"][1]
    floor=longitudinal_drop(t,2.5,m)-2.5
    assert floor>2.5*(1/beta-1)>0
    default_bands={str(w): math.asin((hc/w)/momentum(t-hc/w,m))*1e6
                   for w in reported["photon_filter_centers_nm"]}
    return {"round":2483,"beta_at_200keV":beta,"electron_momentum_eV_c":momentum(t,m),
            "best_config_raw_genuine_fraction_estimate":purity,
            "best_config_accidental_fraction_estimate":1-purity,
            "energy_filtered_emitting_fraction_model_assisted":purity/reported["enhancement_best_model_assisted"],
            "true_loss_at_least_2p5_eV_ideal_no_incidence_angle_deficit_floor_eV":floor,
            "vacuum_transverse_electron_angular_caps_urad_at_filter_centers":default_bands,
            "proposed_center":{"photon_eV":e,"electron_deflection_urad":af*1e6,
                               "residual_forward_eV_c":forward,"residual_backward_eV_c":backward,
                               "difference_eV_c":backward-forward,
                               "conditional_difference_kg_m_s":(backward-forward)*x["vacuum_kinematics"]["eV_c_in_kg_m_s"]},
            "proposed_finite_forward":a,"proposed_finite_backward":b,
            "min_separation_for_new_endpoint_readout_eV_c":b["residual_pz_eV_c"][0]-a["residual_pz_eV_c"][1],
            "min_separation_for_new_deficit_readout_eV":b["cPz_minus_residual_energy_eV"][0]-a["cPz_minus_residual_energy_eV"][1]}


def tidy(x):
    if isinstance(x,dict): return {k:tidy(i) for k,i in x.items()}
    if isinstance(x,list): return [tidy(i) for i in x]
    return float(format(x,".12g")) if isinstance(x,float) else x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=tidy(run())
    payload=(json.dumps(result,indent=2)+"\n").encode()
    target=HERE/"results.json"
    if args.check:
        if json.loads(target.read_bytes())!=result: raise SystemExit("Saved recoil bounds differ")
    else: target.write_bytes(payload)
    print(hashlib.sha256(payload).hexdigest()[:12])
