"""Finite-band current via alternating tails; AP Bloch ring audit and Wick countermodel."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
J=.1
WIDTH=2*J
JPRIME=-.2


def flux_each(T):
    if T==0:
        return 0.
    tail=0.
    for m in range(1,67):
        tail+=(-1)**(m+1)*math.exp(-m*WIDTH/T)*(WIDTH*T/m+T*T/m**2)
    return math.pi*T**2/12-tail/math.pi


def solve():
    target=flux_each(.01)-flux_each(.005)
    lo,hi=.005,.060
    for _ in range(63):
        mid=(lo+hi)/2
        if flux_each(.060)-flux_each(mid)>target:
            lo=mid
        else:
            hi=mid
    return (lo+hi)/2


def shannon(prob):
    p=np.array(prob)
    return float(-np.sum(p[p>0]*np.log(p[p>0])))


def run(TL,TR,N):
    k=(np.arange(N)+.5)*2*math.pi/N
    E=-2*J*np.cos(k)
    vel=2*J*np.sin(k)
    f=1/(1+np.exp(E/np.where(vel>0,TL,TR)))
    # A physical finite AP ring, tested by doubling at fixed receiver length.
    fourier=np.fft.ifft(f)
    coeff=fourier[:48]*np.exp(1j*math.pi*np.arange(48)/N)
    delta=np.arange(48)[:,None]-np.arange(48)
    cov=coeff[abs(delta)]
    cov[delta<0]=cov[delta<0].conj()
    S={}
    for n in [1,2,12,24,48]:
        ev=np.clip(np.linalg.eigvalsh(cov[:n,:n]),0,1)
        S[str(n)]=shannon(ev)+shannon(1-ev)
    increments={}
    for start,stop in [(12,24),(24,48)]:
        th=sum(math.log(math.sinh(math.pi*T*stop/(2*J))/math.sinh(math.pi*T*start/(2*J)))/6
               for T in [TL,TR])
        increments[f"{start}_{stop}"]=[S[str(stop)]-S[str(start)],th]
    # Independent random sign in each bath. All one-body occupations, including each incoming k,
    # remain identical after forgetting the two preparation records.
    z=[]
    for side in [vel>0,vel<0]:
        g=f*(1-f)*np.cos(k)*side
        assert np.max(f+g)<1+1e-12 and np.min(f-g)>-1e-12
        assert abs(g.mean())<1e-12
        z.append(abs(np.mean(g*np.exp(1j*k)))**2)
    extra=sum(z)
    mixed_double=.25-abs(coeff[1])**2-extra
    middle=.5-mixed_double
    alt=[mixed_double,mixed_double,middle+abs(coeff[1]),middle-abs(coeff[1])]
    assert min(alt)>0
    s_alt=shannon(alt)
    base=np.array([.25-abs(coeff[1])**2]*2+[.25+abs(coeff[1])**2+abs(coeff[1]),
                                               .25+abs(coeff[1])**2-abs(coeff[1])])
    change=np.array([-extra,-extra,extra,extra])/base
    assert max(abs(change))<.1
    rel=float(base@sum((-1)**m*change**m/(m*(m-1)) for m in range(2,25)))
    assert rel>0 and abs(rel-(S["2"]-s_alt))<2e-14
    exact_flux=flux_each(TL)-flux_each(TR)
    direct=np.mean(f*vel*E)
    assert abs(exact_flux-direct)<5e-11
    return {"temperatures":[TL,TR],"Q_series":exact_flux,"Q_AP_momentum":float(direct),
            "force_per_bond":float(2*JPRIME*coeff[1].real),
            "block_entropy":S,"differences_lattice_and_CFT":increments,
            "Gaussian_two_site_double_probability":float(.25-abs(coeff[1])**2),
            "non_Gaussian_same_cov_double_probability":mixed_double,
            "non_Gaussian_S2":s_alt,"S2_deficit_at_fixed_covariance":rel}


def get():
    near=solve()
    r={}
    for k,tl,tr in [("cold",.01,.005),("equal_current",.06,near),("warm",.12,.04)]:
        item=run(tl,tr,131072)
        small=run(tl,tr,65536)
        assert abs(item["block_entropy"]["48"]-small["block_entropy"]["48"])<2e-7
        r[k]=item
    assert abs(r["cold"]["Q_series"]-r["equal_current"]["Q_series"])<1e-16
    return r


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    else: np.testing.assert_allclose(a,b,atol=2e-10,rtol=2e-10)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=get()
    path=HERE/"independent_results.json"
    if args.check:
        compare(result,json.loads(path.read_text(encoding="utf8")));print("2970 independent AP chain and non-Gaussian receipts OK")
    else:path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
