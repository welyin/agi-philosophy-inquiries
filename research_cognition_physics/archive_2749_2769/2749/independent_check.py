"""Independent null crossing, downstream receipts and sharp aperture loss."""
import argparse
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def one_ray(e,pz,px,v0,x0,d):
    # Reconstruct using ordinary Minkowski time and coordinate speed.
    vz=pz/e
    vx=px/e
    transit=d/(1-vz)
    td=v0+transit
    zd=v0+vz*transit
    xd=x0+vx*transit
    vd=(td+zd)/2
    assert td-zd==d
    minus=e-pz
    assert (vd-v0)*minus==d*(e+pz)/2
    assert (xd-x0)*minus==d*px
    alpha,b,c=F(1,7),F(3,5),F(-2,9)
    direct=minus*(alpha+b*v0+c*x0)
    reco=minus*(alpha+b*vd+c*xd)-d*(b*(e+pz)/2+c*px)
    assert direct==reco
    return vd,xd,minus


def stationary_stress_profile(pz_over_e):
    # Integrate T_{kk} of a finite Gaussian longitudinal density on t=z.
    v0=1.39
    e=2.5
    speed=float(pz_over_e)
    width=.17
    minus=e*(1-speed)
    points=np.linspace(v0-11*width/(1-speed),v0+11*width/(1-speed),20001)
    offset=(1-speed)*(points-v0)
    density=np.exp(-.5*(offset/width)**2)/(np.sqrt(2*np.pi)*width)
    integrand=density*minus**2/e*(1.1+.42*points)
    h=points[1]-points[0]
    result=(integrand.sum()-(integrand[0]+integrand[-1])/2)*h
    assert abs(result-minus*(1.1+.42*v0))<1e-9
    return result


def tail(radius,lag,d):
    lim_r=2*d*d/(d*d+radius*radius)
    lim_v=2*d/(d+2*lag)
    bound=max(lim_r,lim_v)
    accepted=missed=0
    for numerator in range(1,601):
        ratio=F(numerator,64)
        pz=(ratio**2-1)/(1+ratio**2)
        px=2*ratio/(1+ratio**2)
        vd,xd,minus=one_ray(F(1),pz,px,F(0),F(0),d)
        if xd>radius or vd>lag:
            assert minus<=bound
            missed+=1
        else:
            accepted+=1
    threshold=min(float(radius/d),np.sqrt(float(2*lag/d)))
    near=threshold*(1+1e-8)
    assert abs(2/(1+near**2)-float(bound))<3e-8
    return {"radius":float(radius),"lag":float(lag),"sharp_tail":round(float(bound),8),
            "captured":accepted,"escaped":missed}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    rays=[]
    for sign in [1,-1]:
        pairs=[(F(1),sign*F(3,5)),(F(2),-sign*F(3,5))]
        weighted=0
        for v,pz in pairs:
            vd,xd,weight=one_ray(F(1),pz,F(4,5),v,F(0),F(1,4))
            weighted+=v*weight
        rays.append(str(weighted))
    assert set(rays)=={"18/5","12/5"}
    for i in range(-24,25):
        z=F(i,32)
        for j in range(-4,5):
            x=F(j,16)
            if z*z+x*x<1:
                one_ray(F(2),2*z,2*x,F(3,4),F(-1,3),F(1,2))
    result={"round":2749,"timing_receipts":rays,
            "finite_full_stress_samples":[round(stationary_stress_profile(s),8)
                for s in [-0.51,0.2,0.83]],
            "loss_by_window":[tail(F(3),F(1),F(1)),tail(F(1,2),F(4),F(1))]}
    raw=(json.dumps(result,indent=2)+"\n").encode()
    dest=HERE/"independent_results.json"
    if args.check:
        assert dest.read_bytes()==raw
    else:
        with dest.open("xb") as f:
            f.write(raw)
    print("2749 independent verified",hashlib.sha256(raw).hexdigest()[:12])


if __name__=="__main__":
    main()
