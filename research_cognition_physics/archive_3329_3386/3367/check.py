"""Alternating critical Ising materials, semi-infinite terminal spectra and calorimetry."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np
from numpy.polynomial.legendre import leggauss

HERE = Path(__file__).resolve().parent
INPUT = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
LEADS = [INPUT["left"],INPUT["right"]]


def bulk(lead):
    g,d,om = lead["g"],lead["d"],lead["Omega"]
    assert math.isclose(g*om,d*d,rel_tol=1e-14)
    s = (g+om)**2
    delta = math.sqrt(max(0.,(g-om)**2*((g+om)**2+4*d*d)))
    inner = [math.sqrt(2*(s-delta)),math.sqrt(2*(s+delta))]
    return dict(velocity=2*d*d/(g+om),positive_bands=[[0.,inner[0]],[inner[1],2*(g+om)]])


def surface(e, a,b,c):
    # Outward sequence a,b,c,b (a,b,c are twice the spin couplings).
    e = np.atleast_1d(e)
    if a==b==c:
        inside = abs(e)<2*a
        val = (e-1j*np.sqrt(np.maximum(0.,4*a*a-e*e)))/(2*a*a)
        return np.where(inside,val,0j)
    qa = b*b*(a*a+b*b-e*e)
    qb = e*(e*e-a*a-c*c)
    qc = c*c+b*b-e*e
    discriminant = qb*qb-4*qa*qc
    inside = discriminant<0
    z = np.zeros(len(e),complex)
    z[inside] = (-qb[inside]/(2*qa[inside])
                 -1j*np.sqrt(-discriminant[inside])/(2*np.abs(qa[inside])))
    # Zero is a sentinel only for the scattering routine, not G in a gap.
    return z


def transmission(e,contact):
    left,right = LEADS
    gl = surface(e,2*left["Omega"],2*left["d"],2*left["g"])
    gr = surface(e,2*right["g"],2*right["d"],2*right["Omega"])
    tau2 = (2*contact)**2
    trans = 4*tau2*gl.imag*gr.imag/abs(1-tau2*gl*gr)**2
    assert np.min(trans)>=0 and np.max(trans)<1+1e-11
    return trans


def angles(d):
    t,C = INPUT["source"]["t"],INPUT["source"]["C"]
    total,prod = (C+d)/(12*t),d/(4*t)
    q = (total+math.sqrt(total**2-4*prod))/2
    r = prod/q
    x,y = [4*math.acos(1-u) for u in (q,r)]
    assert x+y < math.pi and abs(4*t*q*r-d)<1e-12
    return [x,y]


def finite_current(temperatures,contact,nodes):
    left,right = (bulk(lead) for lead in LEADS)
    tl,tr = temperatures
    z,gw = leggauss(nodes)
    theta = (z+1)*math.pi/2
    value = 0.
    by_band = []
    for low,high in left["positive_bands"]:
        subtotal = 0.
        for rlow,rhigh in right["positive_bands"]:
            lo,hi = max(low,rlow),min(high,rhigh)
            if hi<=lo:
                continue
            e = lo+(hi-lo)*(1-np.cos(theta))/2
            weights = gw*math.pi/4*(hi-lo)*np.sin(theta)
            occupations = 1/(1+np.exp(e/tl))-1/(1+np.exp(e/tr))
            subtotal += np.sum(weights*e*transmission(e,contact)*occupations)/(2*math.pi)
        by_band.append(subtotal)
        value += subtotal
    return float(value),by_band


def derive():
    inp = INPUT
    results = {"bulk":{side:bulk(inp[side]) for side in ["left","right"]},"contacts":[]}
    err = 0.
    for di in inp["interface_d"]:
        ratio = di/math.sqrt(inp["left"]["Omega"]*inp["right"]["g"])
        t0 = 4*ratio**2/(1+ratio**2)**2
        assert abs(transmission([0.],di)[0]-t0)<2e-15
        thresholds = [inp["source"]["D0"]+s*di for s in (-1,1)]
        row = dict(dI=di,s=ratio,T0=t0,physical_angle_pairs=[angles(x) for x in thresholds],
                   probe_transmissions=transmission(inp["probe_energies"],di).tolist(),heat=[])
        for tl,tr in inp["temperature_pairs"]:
            ja,_ = finite_current((tl,tr),di,inp["quadratures"][0])
            jb,parts = finite_current((tl,tr),di,inp["quadratures"][1])
            err=max(err,abs(ja-jb))
            ir=t0*math.pi*(tl**2-tr**2)/24
            reverse,_=finite_current((tr,tl),di,inp["quadratures"][0])
            eq,_=finite_current((tl,tl),di,inp["quadratures"][0])
            assert abs(jb+reverse)<2e-12 and eq==0
            row["heat"].append(dict(TL=tl,TR=tr,J=jb,IR=ir,relative_to_IR=jb/ir-1,
                                     by_left_band=parts,entropy_rate=jb*(1/tr-1/tl)))
        results["contacts"].append(row)
    results["max_absolute_quadrature_change"]=err
    weak,strong=results["contacts"][0],results["contacts"][-1]
    assert weak["T0"]==strong["T0"] and err<2e-12
    results["dual_weak_minus_strong_at_same_T0"]={
        "at_probe_energies":(np.array(weak["probe_transmissions"])-strong["probe_transmissions"]).tolist(),
        "currents":[a["J"]-b["J"] for a,b in zip(weak["heat"],strong["heat"])]}
    d1,d2=weak["dI"],strong["dI"]
    def difference(temp):
        pair=(temp,temp/2)
        return finite_current(pair,d1,96)[0]-finite_current(pair,d2,96)[0]
    lo,hi=inp["crossing_bracket_hot_temperature"]
    assert difference(lo)>0 and difference(hi)<0
    for _ in range(35):
        mid=(lo+hi)/2
        if difference(mid)>0:
            lo=mid
        else:
            hi=mid
    results["a_crossing_at_TL_over_TR_two"]=[lo,hi]
    temp_err,flux_err=inp["thermometer_absolute_radius"],inp["calorimeter_absolute_radius"]
    boxes=[]
    for tl,tr in inp["temperature_pairs"][-2:]:
        jbox=[]
        for di in (d1,d2):
            low=finite_current((tl-temp_err,tr+temp_err),di,192)[0]-flux_err
            high=finite_current((tl+temp_err,tr-temp_err),di,192)[0]+flux_err
            jbox.append([low,high])
        boxes.append(dict(TL=tl,TR=tr,weak_minus_strong=[jbox[0][0]-jbox[1][1],
                                                       jbox[0][1]-jbox[1][0]]))
    assert boxes[0]["weak_minus_strong"][0]>0 and boxes[1]["weak_minus_strong"][1]<0
    results["instrument_and_thermal_error_boxes"]=boxes
    return results


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=2e-8,abs_tol=1e-13),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=derive()
    dest=HERE/"results.json"
    if args.check:
        compare(out,json.loads(dest.read_text(encoding="utf-8")))
        print("3367 bulk, junction, thermal balance and dual-contact holdouts passed")
    else:
        dest.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8")
