"""Exact SR endpoint recoil, arbitrary intermediate proper dwell, one returned photon."""

import argparse
import hashlib
import json
import math
from pathlib import Path


def mass(energy, momentum):
    return math.sqrt((energy-momentum)*(energy+momentum))


def round_trip(ma, mb, gap, distance, dwell, back):
    e=gap*(1-gap/(2*ma))
    ea,pa=ma-e,-e
    eb,pb=mb+e,e
    beta_a=pa/ea
    beta_b=pb/eb
    gamma_a=ea/mass(ea,pa)
    gamma_b=eb/mass(eb,pb)
    t1=distance
    t2=t1+gamma_b*dwell
    x2=distance+beta_b*(t2-t1)
    t3=(x2+t2)/(1+beta_a)
    x3=beta_a*t3
    assert abs(x2-x3-(t3-t2))<1e-12
    da=math.sqrt((1-beta_a)/(1+beta_a))
    db=math.sqrt((1+beta_b)/(1-beta_b))
    proper_a=t3/gamma_a
    assert abs(proper_a-da*(2*distance+db*dwell))<1e-12
    absorbed=gamma_a*back*(1+beta_a)
    ma_final=mass(ea+back,pa-back)
    mb_final=mass(eb-back,pb+back)
    inc_a=ma_final-(ma-gap)
    inc_b=mb_final-mb
    assert abs(absorbed-inc_a-inc_a**2/(2*(ma-gap)))<1e-12
    assert abs(absorbed*da-back)<1e-12
    assert abs((ea+back)+(eb-back)-(ma+mb))<1e-12
    assert abs(pa-back+pb+back)<1e-12
    # Full energy centroid after the original pulse emission and after the return.
    xf_b=x2+(pb+back)/(eb-back)*(t3-t2)
    assert abs((ea+back)*x3+(eb-back)*xf_b-mb*distance)<1e-11
    assert inc_b>=-1e-13
    return {"A_echo_proper_time":proper_a,"local_return_photon_energy":absorbed,
            "B_rest_energy_gain":inc_b,"B_kinetic_energy_final":eb-back-mb_final,
            "A_absorber_rest_mass_gain_at_reception":inc_a,
            "final_A_position":x3,"final_B_position":xf_b,
            "total_final_energy":ma+mb,"total_final_momentum":0.0}


def calculate():
    ma, mb, gap, distance=20.,144/25,4.,1.
    e=gap*(1-gap/(2*ma))
    db=math.sqrt(1+2*e/mb)
    da=ma/(ma-gap)
    elastic=e/db**2
    data={}
    for label,back in (("elastic",elastic),("internal_storage",elastic/2)):
        data[label]={str(d):round_trip(ma,mb,gap,distance,d,back) for d in (0.,.25,1.)}
    return {"units":"Delta=c=L=1", "emitter_initial_rest_energy":ma,
        "receiver_initial_rest_energy":mb,"initial_rest_gap":gap,
        "outgoing_lab_photon_energy":e,"outgoing_emitter_Doppler":da,
        "forward_absorber_Doppler":db,"maximum_rest_gain_if_return_energy_tends_to_zero":mb*(db-1),
        "closed_elastic_return_lab_energy":elastic,"chosen_inelastic_return_lab_energy":elastic/2,
        "bound_delta_B_rest_for_0.03_local_energy_error":db**2*da*.03,
        "by_internal_response_and_proper_dwell":data}


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,float):
        return round(x,10) if abs(x)>1e-13 else 0.
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    body=json.dumps(rounded(calculate()), ensure_ascii=False, indent=2)+"\n"
    out=Path(__file__).with_name("independent_results.json")
    if parser.parse_args().check:
        assert body==out.read_text(encoding="utf-8")
    else:
        out.write_text(body,encoding="utf-8")
    print(hashlib.sha256(body.encode()).hexdigest()[:12])
