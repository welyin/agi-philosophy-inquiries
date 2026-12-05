"""Parallel and tilted finite pencils on the same registered null ray."""
import argparse
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
OUT=HERE/"independent_results.json"


def close(a,b,tol=2e-11):
    np.testing.assert_allclose(a,b,atol=tol,rtol=0)


def number(x):
    v=round(float(x),11)
    return v if v else 0.


def profile(x,eps):
    a,b=math.sin(math.pi*x),math.cos(math.pi*x)
    return (eps*a**4,4*math.pi*eps*a**3*b,
            4*math.pi**2*eps*(3*a*a*b*b-a**4))


def slope(x,y,r,eps):
    a,d,b,db,ap,dap,bp,dbp,am,dam,bm,dbm,_,_,_,_=y
    S,s,ds=profile(x,eps)
    iso=-r-s*s
    tf=ds+2*d*s/a
    # Directly integrate all columns of the two scalar ray propagators.
    kp,km=-r+tf,-r-tf
    return np.array([d,iso*a,db,iso*b,dap,kp*ap,dbp,kp*bp,
                     dam,km*am,dbm,km*bm,math.exp(-2*S)/a**2,
                     math.exp(2*S)/a**2,1/a**2,s*s])


def propagators(r,eps,steps):
    y=np.array([1.,0.,0.,1.,1.,0.,0.,1.,1.,0.,0.,1.,0.,0.,0.,0.])
    h=1/steps
    for i in range(steps):
        x=i*h
        k1=slope(x,y,r,eps)
        k2=slope(x+h/2,y+h*k1/2,r,eps)
        k3=slope(x+h/2,y+h*k2/2,r,eps)
        k4=slope(x+h,y+h*k3,r,eps)
        y=y+h*(k1+2*k2+2*k3+k4)/6
        if i%37==0:
            S=profile(x+h,eps)[0]
            close(y[4]*y[8],y[0]**2)
            close(y[4],y[0]*math.exp(S))
            close(y[8],y[0]*math.exp(-S))
    a,d,b,db,ap,dap,bp,dbp,am,dam,bm,dbm,jp,jm,j0,integral=y
    close([ap,dap,am,dam],[a,d,a,d])
    close([bp,bm,b],a*np.array([jp,jm,j0]))
    close(integral,5*math.pi**2*eps**2/8)
    close([ap*dbp-dap*bp,am*dbm-dam*bm,a*db-d*b],[1,1,1])
    return y


def run():
    parent=HERE.parent/"1838"
    registered=json.loads((parent/"results.json").read_bytes())["rows"]
    cfg=json.loads((parent/"inputs.json").read_bytes())
    q_error=cfg["directional_energy_resolution_in_gap_units"]
    eta=1e-4    # An independent weak gravitational matching normalization.
    eps=1e-3    # Peak intermediate log-axis stretch, unrelated to the input clock.
    rows={}
    for sign in (-1,0,1):
        q=registered[f"t2_lambda{sign}"]["null_contractions_times_volume_over_gap"][2]
        r=eta*q
        y=propagators(r,eps,560)
        close(y,propagators(r,eps,1120))
        norm_upper=eta*(q+q_error)+(4*math.pi*eps)**2
        lower_a=1-norm_upper/2
        min_angle_gap=1.5*lower_a*eps
        assert lower_a>0 and y[10]-y[6]>min_angle_gap
        rows[str(sign)]={"old_Q":q, "old_Q_absolute_error":q_error,
                         "baseline_half_Rkk_times_L_squared":number(r),
                         "both_collimated_size_and_velocity":[number(y[0]),number(y[1])],
                         "isotropic_angular_transfer":number(y[2]),
                         "weyl_angular_transfer_2_axes":[number(y[6]),number(y[10])],
                         "angular_anisotropy":number(y[10]-y[6]),
                         "uniform_analytic_gap_lower_over_old_Q_error":number(min_angle_gap),
                         "mean_additional_half_Rkk_times_L_squared":number(y[15])}
    # Entire first-order transfer vanishes for a shifted cubical Legendre moment.
    coeff=[-1,12,-30,20]
    moments=[sum(F(c,i+j+1) for i,c in enumerate(coeff)) for j in range(4)]
    assert moments==[0,0,0,F(1,140)]
    return {"affine_length_units":1, "eta":eta, "peak_log_axis_stretch":eps,
            "angular_response_absolute_error_per_axis_for_proposed_test":eps/4,
            "physical_source_rows":rows,
            "linear_null_profile_moments_power_0_to_3":[str(v) for v in moments],
            "contract":"fixed parallel screen, no caustic, position and slope at the same affine length"}


if __name__=="__main__":
    op=argparse.ArgumentParser(description=__doc__)
    op.add_argument("--check",action="store_true")
    args=op.parse_args()
    value=run()
    if args.check:
        if json.loads(OUT.read_bytes())!=value:
            raise ValueError("Independent stored optical response changed")
        print("1843 independent PASS",hashlib.sha256(OUT.read_bytes()).hexdigest()[:12])
    else:
        OUT.write_text(json.dumps(value,indent=2)+"\n",encoding="utf8")
