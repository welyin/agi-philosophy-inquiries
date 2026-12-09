"""Two moving rank-one blocks with resolved internal position correlations."""
import argparse
import json
import math
from pathlib import Path
import numpy as np


HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))


def sample(d,sigma,n):
    # Six relative Gaussian coordinates with individual variance 2 sigma^2.
    x,w=np.polynomial.hermite.hermgauss(n)
    i=np.arange(n,dtype=float)
    a=1.5
    off=np.sqrt(i[1:]*(i[1:]+a))
    t,u=np.linalg.eigh(np.diag(2*i+1+a)+np.diag(off,1)+np.diag(off,-1))
    longitudinal=d+2*sigma*x[:,None]
    dist2=longitudinal**2+4*sigma**2*t[None,:]
    weights=np.outer(w/math.sqrt(math.pi),u[0]**2)
    return dist2,weights,longitudinal


def results(n):
    h=CFG["spacing"]
    v=CFG["relative_velocity"]
    b1,b2=.12*h,.25*h
    sigma=.004
    sectors=[]
    for d in (0.,h):
        s2,w,sx=sample(d,sigma,n)
        phase1=v**3/(b1*b1+s2)**3
        phase2=v**3/(b2*b2+s2)**3
        split=phase1-phase2
        sectors.append((w,split))
    rows={}
    for label,mixture in (("locked_same",[1.,0.]),("locked_opposite",[0.,1.]),
                          ("independent_internal_superpositions",[.5,.5])):
        mean=sum(f*np.sum(w*x) for f,(w,x) in zip(mixture,sectors))
        re=sum(f*np.sum(w*(-2)*np.sin((x-mean)/2)**2) for f,(w,x) in zip(mixture,sectors))
        im=sum(f*np.sum(w*np.sin(x-mean)) for f,(w,x) in zip(mixture,sectors))
        visibility_loss=-(2*re+re*re+im*im)/(1+math.hypot(1+re,im))
        dark=[f*float(np.sum(w*np.sin(x/2)**2)) for f,(w,x) in zip(mixture,sectors)]
        rows[label]={"mean_arm_phase_difference":float(mean),"visibility_loss":float(visibility_loss),
                     "standard_dark_probability":sum(dark),"same_packet_given_dark":dark[0]/sum(dark)}
    momenta=[]
    for d in (0.,h):
        s2,w,sx=sample(d,sigma,n)
        kick=-6*v**3/(b1*b1+s2)**4
        momenta.append({"internal_distance":d,"external_impulse":float(np.sum(w*kick*b1)),
                        "relative_internal_impulse_along_positive_offset":float(np.sum(w*kick*sx)),
                        "ideal_point_kick":-6*v**3*b1/(b1*b1+d*d)**4})
    # Both bodies in matching superpositions. On a fixed outer branch the Y read compares same/opposite packages.
    ramsey={}
    for b in (b1,b2):
        # Recombine the same local displacement coordinates on both internal paths.
        d2,w,_=sample(0.,sigma,n)
        h2,_,_=sample(h,sigma,n)
        phi=v**3*((b*b+d2)**-3-(b*b+h2)**-3)
        ramsey[str(b)]=float(np.sum(w*np.sin(phi)))
    duration=20*math.sqrt(b2*b2+(h+12*sigma)**2)/v
    single_mass=1/CFG["g_squared"]
    width_final=sigma*math.sqrt(1+(duration/(4*single_mass*sigma**2))**2)
    # Compute the growth directly without catastrophic cancellation.
    u=(duration/(4*single_mass*sigma*sigma))**2
    return {"single_packet_width":sigma,"internal_packet_separation":h,"impact_branches":[b1,b2],
            "v":v,"full_free_window":duration,"max_single_packet_width":width_final,
            "relative_width_growth":u/(math.sqrt(1+u)+1),"phase_tail_fraction_at_ten_scales":5/(16*10**6),
            "sectors":rows,"momenta":momenta,"ideal_recombined_internal_Y":ramsey,
            "max_adiabatic_parameter":v/b1**2}


def close(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:close(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):close(x,y)
    else:
        assert math.isclose(a,b,rel_tol=2e-9,abs_tol=1e-23),(a,b)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    out=results(24)
    close(out,results(16))
    path=HERE/"independent_results.json"
    if args.check:
        close(out,json.loads(path.read_text(encoding="utf-8")))
        print("3532 independent six-coordinate wavepacket and recoil readout verified")
    else:
        path.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8")
