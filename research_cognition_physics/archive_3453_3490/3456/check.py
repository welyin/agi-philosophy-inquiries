"""Spin-filtered Weyl bands, finite-Hund electronic Hessian and subcontinuum poles."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
P=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
ANGLE=json.loads((HERE/P["band"]).read_text(encoding="utf-8"))[-1]["root"]["angle"]
SEA=json.loads((HERE/P["sea"]).read_text(encoding="utf-8"))["integration"][-1]["massless_sea_gradient"]
SPIN=P["spin"]
STIFF=P["exchange_stiffness"]
PLANE=P["easy_plane_operator_coefficient"]*(1-1/(2*SPIN))


def band(k):
    return 2*(math.cos(ANGLE)*np.sin(k)-math.sin(ANGLE)*np.sin(3*k))


def quadrature(q,order):
    nodes,weights=np.polynomial.legendre.leggauss(order)
    half=math.pi/2
    kt=(1+nodes)*half/2
    limits=sorted(set([-half,-q,0.,half]))
    kz=np.concatenate([a+(nodes+1)*(b-a)/2 for a,b in zip(limits,limits[1:])])
    wz=np.concatenate([weights*(b-a)/(2*math.pi) for a,b in zip(limits,limits[1:])])
    weights3=(weights[:,None,None]*weights[None,:,None]*wz[None,None,:])/4
    xy=band(kt)[:,None,None]**2+band(kt)[None,:,None]**2
    f0=band(kz)[None,None,:]
    f1=band(kz+q)[None,None,:]
    e=np.sqrt(xy+f0*f0)
    en=np.sqrt(xy+f1*f1)
    eprod=e*en
    # 1-cos(angle) via the cross product; use direct formula near antiparallel.
    dot=xy+f0*f1
    overlap=np.where(dot>=0,xy*(f1-f0)**2/(2*eprod*(eprod+dot)),
                     (1-dot/eprod)/2)
    return e,en,weights3,overlap


def uniform(hund,order):
    e,_,w,_=quadrature(0.,order)
    r=np.hypot(hund,2*e)
    mass=4*np.sum(w*e**2*(hund/r)**3)/hund
    berry=np.sum(w*(hund/r)**3)
    def energy(u):
        # Rationalized lower energy for both laboratory filters.
        ans=0.
        for eta in (-1,1):
            rad=np.sqrt(hund**2+4*e*e+4*eta*hund*e*u)
            ans+=np.sum(w*(-e-2*(e*e+eta*hund*e*u)/(hund+rad)))
        return ans
    origin=energy(0.)
    energy_changes=[energy(u)-origin for u in P["uniform_orientations"]]
    h=.01
    assert abs(2*(energy(h)-origin)/h**2-mass)<5e-10
    tag=float(abs(band(P["tag_momentum"])))
    return {"bulk_curvature":mass,"leading_24_over_J":24/hund,"electron_Berry":berry,
            "screening_length_leading":math.sqrt((STIFF+SEA)/mass),
            "uniform_energy_shifts":energy_changes,"tag_gap":2*tag,
            "opposite_tag_slopes":[v*2*tag*hund/math.hypot(hund,2*tag) for v in (-1,1)]}


def mode(hund,period,order):
    q=2*math.pi/period
    e,en,w,inter=quadrature(q,order)
    val=-e
    rad=np.hypot(hund,2*val)
    angle=np.arctan2(-2*val,hund)
    old=val-2*val**2/(hund+rad)
    contact=hund*np.sum(w*np.cos(angle))
    d2=(2*math.sin(q/2))**2
    coeffs=[]
    for orbital in (-1,1):
        newval=orbital*en
        newrad=np.hypot(hund,2*newval)
        newangle=np.arctan2(-2*newval,hund)
        weight=w*(inter if orbital==1 else 1-inter)
        for aligned in (True,False):
            if orbital==-1 and aligned:
                continue
            energy=(newval-2*newval**2/(hund+newrad) if aligned
                    else newval+(hund+newrad)/2)
            gap=energy-old
            add=(angle+newangle)/2
            diff=(angle-newangle)/2
            if aligned:
                zz=np.sin(add)**2
                yy=np.sin(diff)**2
                cross=-np.sin(add)*np.sin(diff)
            else:
                zz=np.cos(add)**2
                yy=np.cos(diff)**2
                cross=np.cos(add)*np.cos(diff)
            factor=hund**2*weight/gap
            coeffs.append((gap**-2,factor*zz,factor*yy,factor*cross/gap))
    zz0=STIFF*d2+contact-sum(z.sum() for _,z,_,_ in coeffs)
    yy0=STIFF*d2+PLANE+contact-sum(y.sum() for _,_,y,_ in coeffs)
    assert abs(yy0-PLANE-STIFF*d2)<1e-7, (hund,period,order,yy0-PLANE-STIFF*d2)
    def dynamic(omega):
        z,y,spin=zz0,yy0,SPIN
        for inverse,wz,wy,wb in coeffs:
            a=omega**2*inverse
            z-=np.sum(wz*a/(1-a))
            y-=np.sum(wy*a/(1-a))
            spin+=np.sum(wb/(1-a))
        return z,y,spin
    lo,hi=0.,2*math.sqrt(zz0*yy0)/SPIN
    threshold=(1-2*math.sqrt(3)*(math.cos(ANGLE)+math.sin(ANGLE))/hund)*2*(math.cos(ANGLE)-3*math.sin(ANGLE))*math.sin(q)
    assert hi<threshold
    for _ in range(35):
        mid=(lo+hi)/2
        z,y,spin=dynamic(mid)
        if z*y>(spin*mid)**2:
            lo=mid
        else:
            hi=mid
    pole=(lo+hi)/2
    z_on,_,berry_on=dynamic(pole)
    return {"period":period,"q":q,"static_z":zz0,"static_y":yy0,
            "static_gain":1/zz0,"pole":pole,"phase_speed":pole/q,
            "quarter_period":math.pi/(2*pole),"y_quadrature_over_z_peak":z_on/(pole*berry_on),
            "electronic_Berry_at_pole":berry_on-SPIN,
            "particle_hole_threshold_lower":threshold}


def compute():
    out={}
    for hund in P["hund_splittings"]:
        runs=[[mode(hund,l,n) for l in P["wave_periods"]] for n in P["quadrature_orders"]]
        rel=max(abs(a[key]/b[key]-1) for a,b in zip(*runs)
                for key in ("static_z","pole","electronic_Berry_at_pole"))
        assert rel<1e-5
        stats=uniform(hund,P["quadrature_orders"][-1])
        stats["uniform_gap_low_frequency"]=math.sqrt(stats["bulk_curvature"]*PLANE)/(SPIN+stats["electron_Berry"])
        stats["max_mesh_change_relative"]=rel
        stats["modes"]=runs[-1]
        out[str(int(hund))]=stats
    out["projected"]={"total_gradient":STIFF+SEA,"Berry":SPIN+1,"coherent_easy_plane":PLANE,
                      "acoustic_speed":math.sqrt((STIFF+SEA)*PLANE)/(SPIN+1)}
    return out


def compare(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(compare(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(compare(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-7,abs_tol=5e-10)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    data=compute()
    path=HERE/"results.json"
    if args.check:
        assert compare(data,json.loads(path.read_text(encoding="utf-8")))
        print("3456 OK: spin canting, Berry phase, finite Hund, calibrated wave and opposite tags")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
