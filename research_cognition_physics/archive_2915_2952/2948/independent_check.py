"""Direct secular roots of an anisotropic fluid and two published depth transfers."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def largest(axes,gamma):
    squares=np.square(axes)
    lo=2*max(squares)
    hi=(2+3*gamma)*max(squares)+1
    for _ in range(65):
        mid=(lo+hi)/2
        if mid==lo or mid==hi:
            break
        if gamma*sum(squares/(mid-2*squares))>1:
            lo=mid
        else:
            hi=mid
    return math.sqrt((lo+hi)/2)


def axis(f,e):
    r=(math.sqrt(4+e*e)+e)/2
    return [f/r,f*r,22.4]


def gamma_from_frequency(axes,f):
    sq=np.square(axes)
    assert f**2>2*max(sq)
    return 1/sum(sq/(f**2-2*sq))


def data_box(r,with_drift):
    # Treat the assigned fit intervals as boxes, not independent Gaussian errors.
    # Wider coordinate-wise extrema also cover all unknown fit covariances.
    f,w,e,z,meas,sm,alpha=r
    lo=np.minimum(axis(f-w,e-z),axis(f-w,e+z))
    hi=np.maximum(axis(f+w,e-z),axis(f+w,e+z))
    other=.005*meas if with_drift else 0.
    return lo,hi,(meas-sm-other)*(1+alpha),(meas+sm+other)*(1+alpha)


def gamma_transfer(sh,deep,drift):
    slo,shi,sl,ss=data_box(sh,drift)
    dlo,dhi,dl,ds=data_box(deep,drift)
    gamma=[gamma_from_frequency(shi,sl),gamma_from_frequency(slo,ss)]
    pred=[largest(dlo,gamma[0])/(1+deep[-1]),largest(dhi,gamma[1])/(1+deep[-1])]
    target=[dl/(1+deep[-1]),ds/(1+deep[-1])]
    return dict(inferred_shallow_gamma=gamma,deep_line_Hz=pred,deep_observed_box_Hz=target,
                residual_box_Hz=[target[0]-pred[1],target[1]-pred[0]])


def calculate():
    # Altmeyer et al., 2007 PRL Table I, two 834.1 G rows, b*alpha = 94,40 times 1e-4.
    shallow=(287.5,.7,.073,.005,519.4,.9,.0094)
    deep=(596.3,.9,.070,.003,1089.,1.2,.0040)
    gs=gamma_from_frequency(axis(shallow[0],shallow[2]),shallow[4]*(1+shallow[-1]))
    gd=gamma_from_frequency(axis(deep[0],deep[2]),deep[4]*(1+deep[-1]))
    transfer=largest(axis(deep[0],deep[2]),gs)/(1+deep[-1])
    model_freq=[largest(axis(r[0],r[2]),2/3)/(1+r[-1]) for r in [shallow,deep]]
    # Duke Table I, small-amplitude shallow line and deep line with the same 25-us pulse.
    sh,deepf=2838.,5938.
    nominal=sh*math.sqrt(18.8/4.6)
    required=4.6*(deepf/sh)**2
    depth_boxes={}
    for width in (6.,16.):
        for multiplier in (1,2):
            a=multiplier
            pred=[(sh-a*width)*math.sqrt((18.8-.9*a)/4.6),
                  (sh+a*width)*math.sqrt((18.8+.9*a)/4.6)]
            depth_boxes[f"shallow_width_{int(width)}_multiplier_{a}"]={
                "prediction_Hz":pred,"deep_minus_prediction_Hz":[deepf-a*18-pred[1],deepf+a*18-pred[0]]}
    # Riedl Eq. (6), moment relaxation. Eliminate the relaxation time
    # via the third real root. This is specific to a pure radial quadrupole.
    values=[]
    for tau in [.2,1.,5.]:
        roots=np.roots([tau,1.,4*tau,2.])
        pole=max(roots,key=lambda z:z.imag)
        f,d=pole.imag,-pole.real
        s=d*d+f*f
        assert 2<s<4 and abs(8*d*d-(4-s)*(s-2))<1e-12
        values.append([tau,float(f),float(d)])
    return dict(innsbruck_nominal_gamma_from_shallow=gs,innsbruck_nominal_gamma_from_deep=gd,
                innsbruck_shallow_trained_deep_prediction_Hz=transfer,
                innsbruck_shallow_trained_deep_residual_Hz=deep[4]-transfer,
                independent_unitarity_predictions_Hz=model_freq,
                innsbruck_fit_boxes=gamma_transfer(shallow,deep,False),
                innsbruck_with_typical_repetition_scatter=gamma_transfer(shallow,deep,True),
                duke_same_duration_shallow_trained_deep_Hz=nominal,
                duke_deep_difference_Hz=deepf-nominal,duke_required_fraction_full_depth_percent=required,
                duke_conditional_depth_widths=depth_boxes,quadrupole_relaxation=values,
                ideal_quadrupole_maximum_damping=1/math.sqrt(8))


def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x: compare(x[k],y[k])
    elif isinstance(x,list):
        assert len(x)==len(y)
        for a,b in zip(x,y): compare(a,b)
    else:
        assert math.isclose(x,y,rel_tol=1e-11,abs_tol=1e-10)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    args=p.add_mutually_exclusive_group(required=True)
    args.add_argument("--write",action="store_true")
    args.add_argument("--check",action="store_true")
    flags=p.parse_args()
    results=calculate()
    file=HERE/"independent_results.json"
    if flags.write:
        file.write_text(json.dumps(results,indent=2,allow_nan=False)+"\n",encoding="utf8")
    else:
        compare(results,json.loads(file.read_bytes()))
        print("2948: two true trap-depth holdouts, fluid poles and damping constraint verified")
