"""Independent crossed quadrupole impulse, shear-force clock, and finite-gap sweep."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def unit(h):
    e=np.linalg.norm(h,axis=-1)
    return h/e[:,None],e


def rotate(spin,h,duration):
    axis,e=unit(h)
    ang=2*e*duration
    return (spin*np.cos(ang)[:,None]+np.cross(axis,spin)*np.sin(ang)[:,None]
            +axis*(np.sum(axis*spin,axis=-1)*(1-np.cos(ang)))[:,None])


def quadrature(n,width,py,m):
    if width==0:
        return np.array([[0.,py,m]]),np.ones(1)
    x,w=np.polynomial.hermite.hermgauss(n)
    px,yy=np.meshgrid(math.sqrt(2)*width*x,py+math.sqrt(2)*width*x,indexing="ij")
    return np.column_stack((px.ravel(),yy.ravel(),np.full(px.size,m))),np.outer(w,w).ravel()/math.pi


def probe(n,width,m,py,delta,rise,delay,steps=1,average=0.):
    k,weight=quadrature(n,width,py,m)
    initial,e0=unit(k)
    vy=float(weight@initial[:,1])
    outcomes=[]
    for impulse in (-delta,delta):
        spin=initial.copy()
        end=k.copy()
        end[:,0]+=impulse
        if rise:
            for j in range(steps):
                fraction=(1-math.cos(math.pi*(j+.5)/steps))/2
                hj=k.copy()
                hj[:,0]+=impulse*fraction
                spin=rotate(spin,hj,rise/steps)
        axis,ef=unit(end)
        along=np.sum(spin*axis,axis=-1)
        lost=float(weight@((1-along)/2))
        work=float(weight@(along*ef-e0))
        # Integrate the delayed force over its actual exposure if average > 0.
        mid=delay+average/2
        window=np.sinc(ef*average/math.pi)
        c,s=np.cos(2*ef*mid)*window,np.sin(2*ef*mid)*window
        measured=(spin*c[:,None]+np.cross(axis,spin)*s[:,None]+axis*(along*(1-c))[:,None])
        force=-float(weight@(end[:,1]*measured[:,0]+end[:,0]*measured[:,1]))
        outcomes.append((force,lost,work))
    return {"signed_force":outcomes[0][0]-outcomes[1][0],
            "gain_over_sudden":(outcomes[0][0]-outcomes[1][0])/(2*delta*vy),
            "negative_projection_mean":(outcomes[0][1]+outcomes[1][1])/2,
            "source_work_mean":(outcomes[0][2]+outcomes[1][2])/2,
            "initial_vy":vy}


def calculate():
    mass,py,delta=1.,.75,.2
    e=math.hypot(mass,py)
    ef=math.hypot(e,delta)
    sampled={}
    for label,width,n in (("plane",0.,1),("packet",.04,28)):
        rows=[]
        for delay,average in ((0,0),(math.pi/(2*ef),0),(math.pi/ef,0),(0,math.pi/ef),(8,8),(0,.1)):
            row=probe(n,width,mass,py,delta,0,delay,average=average)
            if not width:
                c=math.cos(2*ef*(delay+average/2))*np.sinc(ef*average/math.pi)
                exact=1+(e*e-delta*delta)/(ef*ef)*(1-c)
                assert abs(row["gain_over_sudden"]-exact)<2e-12
            else:
                ref=probe(18,width,mass,py,delta,0,delay,average=average)
                assert abs(row["gain_over_sudden"]-ref["gain_over_sudden"])<4e-11
            rows.append({"delay":delay,"exposure":average,**row})
        ramps=[]
        for duration in (.08,2.,12.):
            coarse=probe(n,width,mass,py,delta,duration,0,160)
            fine=probe(n,width,mass,py,delta,duration,0,320)
            diff=abs(fine["gain_over_sudden"]-coarse["gain_over_sudden"])
            assert diff<3e-5
            ramps.append({"rise_time":duration,"gain_last_refinement":diff,**fine})
        sampled[label]={"sudden_rows":rows,"end_of_ramps":ramps}
    return {"settings":{"m":mass,"v":1,"hbar":1,"q":1,"k_y":py,"quad_center_distance":2,
                        "kappa":.05,"impulse":delta,"packet_momentum_rms_per_axis":.04},
            "two_band_gap_after_impulse_at_center":2*ef,
            "adiabatic_plane_gain":2*e/ef,"sudden_plane_negative_weight":(1-e/ef)/2,
            "adiabatic_plane_work":ef-e,"cases":sampled}


def close(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            close(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            close(x,y)
    else:
        assert math.isclose(a,b,rel_tol=3e-9,abs_tol=2e-11),(a,b)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    output=calculate()
    dest=ROOT/"independent_results.json"
    if args.check:
        close(output,json.loads(dest.read_text(encoding="utf-8")))
        print("3519 independent Dirac force clock and two-band ramps verified")
    else:
        dest.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n",encoding="utf-8")
