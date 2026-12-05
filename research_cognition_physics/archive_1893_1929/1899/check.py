"""Check massive ordinary memory, its blind angle, a held-out angular readout and source bounds."""

import argparse
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_bytes())


def exact_kernel(legs, u):
    return (1-u*u)*sum(sign*p*p/(e-p*u) for sign,e,p in legs)


def rational(u):
    return 128*(1-u*u)*(3*u-2)/((17-8*u)*(13-12*u)*(5-4*u))


def direct_tensor(legs, u):
    # Choose the source axis along z and two orthogonal unit vectors on the detector sky.
    angle = math.acos(u)
    n = [math.sin(angle),0.,math.cos(angle)]
    basis1 = [-math.cos(angle),0.,math.sin(angle)]
    basis2 = [0.,1.,0.]
    plus, cross = 0., 0.
    for sign,e,p in legs:
        spatial = [0.,0.,p]
        x,y,z = [sum(a*b for a,b in zip(v,spatial)) for v in (basis1,basis2,n)]
        plus += sign*(x*x-y*y)/(e-z)
        cross += 2*sign*x*y/(e-z)
    return plus,cross


def cm_kernel(a, b, k, u):
    z = k*k*(1-u*u)
    return 2*k**3*u*(1-u*u)*(a*a-b*b)/((a*a+z)*(b*b+z))


def interval_product(intervals):
    lo,hi=1.,1.
    for lower,upper in intervals:
        endpoints = (lo*lower,lo*upper,hi*lower,hi*upper)
        lo,hi = min(endpoints),max(endpoints)
    return lo,hi


def bounds(legs, u, cfg):
    u=float(u)
    d=cfg["absolute_direction_cosine_error"]
    lo,hi=u-d,u+d
    sqmin = 0. if lo<=0<=hi else min(lo*lo,hi*hi)
    angle_band=interval_product([(128.,128.),(1-max(lo*lo,hi*hi),1-sqmin),(3*lo-2,3*hi-2),
                                 (1/(17-8*lo),1/(17-8*hi)),(1/(13-12*lo),1/(13-12*hi)),
                                 (1/(5-4*lo),1/(5-4*hi))])
    # Full 3-vector uncertainty bounds both transverse polarization contractions.
    dp,de=cfg["momentum_vector_width"],cfg["energy_width"]
    packet=0.
    for _,energy,p in legs:
        energy,p=float(energy),float(p)
        denom=min(energy-p*lo,energy-p*hi)
        assert denom>dp+de
        max_abs_nominal=p*p/denom
        packet+=(2*abs(p)*dp+dp*dp+max_abs_nominal*(dp+de))/(denom-dp-de)
    extra=packet+2*cfg["unaccounted_sum_of_in_and_out_kinetic_energies"]+cfg["far_field_and_readout_error_in_source_units"]
    return {"angle_only":[round(x,10) for x in angle_band],"packet_error":round(packet,10),
            "all_sources_and_record":[round(angle_band[0]-extra,10),round(angle_band[1]+extra,10)]}


def calculate():
    cfg=read("inputs.json")
    material=read(cfg["material"])
    masses=list(map(F,material["rest_energies"]))
    arriving=[F(str(x)) for x in material["incoming_A_B"]]
    departing=[F(str(x)) for x in material["outgoing_A_B"]]
    old=read(cfg["old_predictions"])
    assert abs(old["untrained_asymmetric_second_outgoing_p_nominal_and_band"][0]-float(departing[1]))<1e-12
    legs=[]
    for sign,momenta in [(-1,arriving),(1,departing)]:
        for mass,p in zip(masses,momenta):
            square=mass*mass+p*p
            e=F(math.isqrt(square.numerator),math.isqrt(square.denominator))
            assert e*e==square
            legs.append((sign,e,p))
    assert sum(sign*e for sign,e,p in legs)==0 and sum(sign*p for sign,e,p in legs)==0
    v=sum(arriving)/sum(e for sign,e,p in legs if sign<0)
    gamma=1/math.sqrt(1-float(v)**2)
    k=gamma*float(arriving[0]-v*legs[0][1])
    for u in [F(j,100) for j in range(-100,101)] + [v]:
        h=exact_kernel(legs,u)
        assert h==rational(u)
        plus,cross=direct_tensor(legs,float(u))
        assert abs(plus-float(h))<2e-13 and cross==0.
        rest=(float(u)-float(v))/(1-float(v*u))
        from_rest=cm_kernel(*map(float,masses),k,rest)/(gamma*(1-float(v*u)))
        assert abs(from_rest-float(h))<2e-13
    ref,probe=map(F,(cfg["cosine_training"],cfg["cosine_holdout"]))
    moment=exact_kernel(legs,probe)
    reference=exact_kernel(legs,ref)
    reverse=exact_kernel(legs,-probe)
    assert exact_kernel(legs,v)==0 and moment>0 and reverse<0 and reference<0
    # Same reservoirs, with or without a reverse-oriented COM reflection in the hidden ports.
    spectator_k=float(cfg["spectator_cm_k"])
    spectator=-cm_kernel(*map(float,masses),spectator_k,float(probe))
    assert moment+spectator<0 and cm_kernel(*map(float,masses),spectator_k,0.)==0
    for m in masses:
        e=math.hypot(float(m),spectator_k)
        u=spectator_k/(e+float(m))
        assert abs((1-u*u)*spectator_k**2/(e-spectator_k*u)-2*(e-float(m)))<2e-15
    mirror_training=F(cfg["mirror_contrast_training_cosine"])
    budget={str(u):bounds(legs,u,cfg) for u in (ref,probe,-probe,v,mirror_training,-mirror_training)}
    contrast=lambda u:(exact_kernel(legs,u)-exact_kernel(legs,-u))/2
    ratio=contrast(probe)/contrast(mirror_training)
    assert ratio<0
    def odd_band(u):
        low,high=budget[str(u)]["all_sources_and_record"]
        other_low,other_high=budget[str(-u)]["all_sources_and_record"]
        return [(low-other_high)/2,(high-other_low)/2]
    first_odd,second_odd=odd_band(mirror_training),odd_band(probe)
    assert first_odd[1]<0<second_odd[0]
    ref_band=budget[str(ref)]["all_sources_and_record"]
    target_band=budget[str(probe)]["all_sources_and_record"]
    assert ref_band[1]<0<target_band[0]
    ratios=[t/r for t in target_band for r in ref_band]
    interval_start=cfg["first_event_half_duration"]+cfg["first_event_radius"]+cfg["timing_margin_each_edge"]
    interval_end=(1-cfg["return_envelope_speed"])*cfg["earliest_return_source_time"]-cfg["return_envelope_additive_radius"]-cfg["timing_margin_each_edge"]
    l,r=cfg["registered_plateau_read"]
    assert interval_start<l<r<interval_end
    sigma_p=cfg["illustrative_gaussian_momentum_sigma"]
    assert .5/sigma_p<cfg["envelope_length_in_hbar_c_per_rest_energy"]/10
    return {"four_momenta_E_p": [[sign,str(e),str(p)] for sign,e,p in legs],
            "cm_velocity_and_interior_zero":str(v),"cm_relative_momentum":round(k,10),
            "kernel_in_mass_unit":{str(u):str(exact_kernel(legs,u)) for u in (ref,probe,-probe,v)},
            "held_out_to_ref":str(moment/reference),
            "mirrored_conditional_half_difference":str((moment-reverse)/2),
            "mirrored_training_half_difference":str(contrast(mirror_training)),
            "mirror_heldout_to_train":str(ratio),
            "mirror_difference_intervals":[[round(x,10) for x in band] for band in (first_odd,second_odd)],
            "blind_equal_mirror_average":str((moment+reverse)/2),
            "angular_bounds":budget,"heldout_to_ref_interval":[round(min(ratios),8),round(max(ratios),8)],
            "hidden_spectator_change":round(spectator,10),"hidden_heldout_value":round(float(moment)+spectator,10),
            "minimum_missing_in_plus_out_kinetic_budget_to_erase_nominal_sign":round(float(moment)/2,10),
            "example_clean_retarded_plateau_interval":[round(interval_start,5),round(interval_end,5)],
            "lineage_L":read(cfg["ancestry"])["symmetric_ancestry_return_window"],
            "heat_carrier_original_ready_tag":old["heat_carrier_ready_tag"][-1]}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result=calculate()
    wire=json.dumps(result,indent=2)+"\n"
    if parser.parse_args().check:
        assert result==read("results.json")
    else:
        (HERE/"results.json").write_text(wire,encoding="utf-8")
    print("1899 main",hashlib.sha256(wire.encode()).hexdigest()[:12])
