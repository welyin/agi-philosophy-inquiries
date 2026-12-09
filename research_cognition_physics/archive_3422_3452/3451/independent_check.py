"""Read both original positive bands with finite-width packets and two position exposures."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

D=Path(__file__).resolve().parent
C=json.loads((D/"inputs.json").read_text(encoding="utf8"))


def run():
    material=json.loads((D/C["material"]).read_text(encoding="utf8"))[-1]["root"]
    a=material["angle"]
    def f(k):
        return 2*(np.cos(a)*np.sin(k)-np.sin(a)*np.sin(3*k))
    def df(k):
        return 2*(np.cos(a)*np.cos(k)-3*np.sin(a)*np.cos(3*k))
    mesh=52
    k=np.pi*((np.arange(mesh)+.5)/mesh-.5)
    f2=f(k)**2
    xx,yy,zz=np.ix_(f2,f2,f2)
    masses=material["masses"]
    N,s=C["loaded"]["clock"],C["loaded"]["strain"]
    g=C["g_over_unstrained_gc"]/sum(np.mean((m*m+xx+yy+zz)**-.5) for m in masses)
    lam=np.exp(-C["chi"]*s)
    lo,hi=0.,2.
    for _ in range(55):
        mid=(lo+hi)/2
        if sum(np.mean((m*m+xx+yy+lam**2*zz+mid)**-.5) for m in masses)>1/g:
            lo=mid
        else:
            hi=mid
    gap2=(lo+hi)/2
    length=16384
    p=2*np.pi*np.fft.fftfreq(length)
    labels=(np.arange(length)+length//2)%length-length//2
    physical_baseline=C["external_baseline"]
    marker_span=physical_baseline/(1+s)
    rows=[]
    for p0 in (.2,.4,.6):
        species=[]
        for m in masses:
            M=np.sqrt(m*m+gap2)
            Ek=np.sqrt(M*M+lam*lam*f(p)**2)
            c1=np.sqrt((1+M/Ek)/2)
            c2=lam*f(p)/(2*Ek*c1)
            v=N*lam**2*f(p0)*df(p0)/np.sqrt(M*M+lam**2*f(p0)**2)
            estimates=[]
            for width in (24,48):
                delta=(p-p0+np.pi)%(2*np.pi)-np.pi
                envelope=np.exp(-(width*delta)**2)
                envelope/=np.linalg.norm(envelope)
                def shape(t):
                    amp=envelope*np.exp(-1j*t*N*Ek)
                    prob=sum(abs(np.fft.ifft(amp*spin, norm="ortho"))**2 for spin in (c1,c2))
                    center=float(labels@prob)
                    rms=float(np.sqrt(((labels-center)**2)@prob))
                    assert np.sum(prob[abs(labels)>7900])<1e-12
                    return center,rms
                t=marker_span/v
                initial,_=shape(0.)
                final,rms=shape(t)
                measured=(final-initial)/t
                spectrum=float(np.sum(envelope**2*N*lam**2*f(p)*df(p)/Ek))
                assert abs(measured-spectrum)<2e-10
                estimates.append(dict(packet_width=width,centroid_flight=marker_span/measured,
                                      velocity_site=measured,final_width=rms))
            ext=(4*estimates[1]["velocity_site"]-estimates[0]["velocity_site"])/3
            assert abs(ext/v-1)<1.5e-5
            species.append(dict(mass=m,narrow_flight=marker_span/v,
                                extrapolated_velocity=ext,packets=estimates))
        rows.append(dict(phase=p0,species=species))
    heavy,light=masses
    def infer(key):
        c=[]
        for r in (rows[0],rows[-1]):
            def vel(entry):
                return entry["extrapolated_velocity"] if key=="extrapolated" else entry["packets"][key]["velocity_site"]
            vh,vl=map(vel,r["species"])
            c.append((heavy**2-light**2)/((vl/vh)**2-1)-light**2)
        lam2=(c[1]-c[0])/(f(.6)**2-f(.2)**2)
        return dict(lambda_squared=lam2,gap_squared=c[0]-lam2*f(.2)**2)
    return dict(initial_widths=[24,48],ring_sites=length,marker_span=marker_span,
                loaded_gap_squared=gap2,exact_lambda_squared=lam*lam,rows=rows,
                inverse_width24=infer(0),inverse_width48=infer(1),inverse_extrapolated=infer("extrapolated"))


def equal(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-8,abs_tol=1e-8)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    chk=ap.parse_args().check
    out=D/"independent_results.json"
    result=run()
    if chk:
        assert equal(result,json.loads(out.read_text(encoding="utf8")))
    else:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(result["inverse_width24"],result["inverse_width48"],result["inverse_extrapolated"])
