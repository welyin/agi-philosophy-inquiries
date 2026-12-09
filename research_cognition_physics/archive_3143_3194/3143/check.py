"""Mass, radius response and a signed soft tensor on a heterotic circle."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def state(n,w,nr,radius,slope):
    nl=nr+.5-n*w
    assert nl>=0 and int(nl)==nl
    pl=n/radius+w*radius/slope
    pr=n/radius-w*radius/slope
    a=pl*pl+4*(nl-1)/slope
    b=pr*pr+4*(nr-.5)/slope
    assert math.isclose(a,b,abs_tol=1e-11)
    return {"N_L":nl,"N_R":nr,"mass":math.sqrt(max(0.,b)),
            "d_mass_squared_d_log_radius":-2*pr*pl}


def amplitude(p,m1,m2,angle,ray,weights):
    delta=np.radians(angle)
    before=np.array([0.,0.,p])
    after=p*np.array([np.sin(delta),0.,np.cos(delta)])
    total=np.zeros((4,4))
    hard=[]
    for mass,v,sign,g in ((m1,before,-1,weights[0]),(m2,-before,-1,weights[1]),
                         (m1,after,1,weights[0]),(m2,-after,1,weights[1])):
        E=np.hypot(mass,p)
        k=np.r_[E,v]
        total+=sign*g*np.outer(k,k)/(E-ray*v[2])
        hard.append(sign*k)
    assert np.linalg.norm(sum(hard))<1e-12
    ward=np.array([1.,0,0,-ray]) @ total
    return total[1,1]-total[2,2],float(np.linalg.norm(ward))


def measurements(cfg):
    m1,m2=cfg["momentum_state_mass"],cfg["winding_state_mass"]
    radius,slope=1/m1,1/(m1*m2)
    st={}
    for n,w,nr in ((1,0,.5),(0,1,.5),(1,1,.5),(1,-1,.5),(0,0,1.5),(0,0,.5)):
        key=f"{n},{w},{nr}"
        st[key]=state(n,w,nr,radius,slope)
        # Independent finite difference of physical-state mass squared.
        h=1e-5
        fm=lambda rad:state(n,w,nr,rad,slope)["mass"]**2
        numeric=(fm(radius*math.exp(h))-fm(radius*math.exp(-h)))/(2*h)
        assert abs(numeric-st[key]["d_mass_squared_d_log_radius"])<1e-7
    p=cfg["cm_momentum"]
    E1,E2=np.hypot(m1,p),np.hypot(m2,p)
    # Residue apart from common normalization. External oscillators are neutral spectators.
    forward=(E1*E2+p*p)**2-(m1*m2)**2
    assert forward>0
    angle=cfg["angle_degrees"]
    plus,ward=amplitude(p,m1,m2,angle,1,[1,1])
    minus,ward2=amplitude(p,m1,m2,angle,-1,[1,1])
    assert max(ward,ward2)<1e-12
    z=np.cos(np.radians(angle))
    ratio=(1/(E1-p*z)+1/(E2+p*z))/(1/(E1+p*z)+1/(E2-p*z))
    assert np.isclose(plus/minus,ratio)
    _,broken=amplitude(p,m1,m2,angle,1,[1,.8])
    assert broken>1e-4
    limit=(1/(E1-p)+1/(E2+p))/(1/(E1+p)+1/(E2-p))
    assert state(1,1,.5,math.sqrt(slope),slope)["mass"]==0
    return {"radius":radius,"alpha_prime":slope,"states":st,
            "mixed_mass_at_shifted_radius":state(1,1,.5,radius*(1+cfg["radius_fractional_test"]),slope)["mass"],
            "elastic_forward_residue_in_common_units":forward,
            "soft_plus_at_forward_ray":plus,"soft_plus_at_backward_ray":minus,
            "forward_over_backward_soft_power":ratio**2,
            "ordered_forward_limit_power_ratio":limit**2,
            "ward_norm_if_winding_source_reduced_20_percent":broken}


def rounded(x):
    if isinstance(x,dict):return {k:rounded(v) for k,v in x.items()}
    return float(format(x,".9g"))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    data=rounded(measurements(cfg))
    if parser.parse_args().check:
        assert data==json.loads((HERE/"results.json").read_text(encoding="utf8"))
        print("3143 main OK")
    else:print(json.dumps(data,indent=2))
