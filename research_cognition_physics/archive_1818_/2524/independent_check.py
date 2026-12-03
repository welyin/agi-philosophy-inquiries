"""Single-bright address interference with the same purified Gibbs registers."""
import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def compact(x):
    if isinstance(x,list):
        return [compact(y) for y in x]
    if isinstance(x,dict):
        return {k:compact(y) for k,y in x.items()}
    if isinstance(x,(np.floating,float)):
        return float(format(x,".10g"))
    return x


def one_test(k,U,d):
    q=np.sqrt(k*k-U)
    s=np.sin(q)
    den=np.cos(q)-1j*(k/q+q/k)*s/2
    t=np.exp(-1j*k)/den
    r=-1j*(k/q-q/k)*s/(2*den)
    assert np.max(abs(np.abs(r)**2+np.abs(t)**2-1))<1e-11
    def avg(v):
        return (v[:-1].mean()+v[1:].mean())/2
    R=avg(abs(r)**2)
    z=avg(abs(r)**2*np.exp(2j*k*d))
    common=avg(abs(t)**2)+z
    independent=abs(avg(t))**2
    phase_err=np.max(abs(2*k*d-2*np.pi*round((k[0]+k[-1])*d/(2*np.pi))))
    lower=np.cos(min(np.pi,phase_err))
    assert z.real/R>=lower-1e-10
    return np.array([R,z.real/R,z.imag/R,common.real,common.imag,independent,lower])


def prob(word,ds):
    val=Fraction(1)
    for w,d in zip(word,ds):
        val*=Fraction(d**(2-w),d*d+d+1)
    return val


def run():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    src=json.loads((HERE/cfg["source"]).read_bytes())
    ds=src["fugacity_denominators"][-1]
    pi,pf,pd=[prob(w,ds) for w in (src["initial"],src["flipped"],[0]*4)]
    steer=4*pd*pi*pf/(pi+pf)
    n=64
    y0=np.pi*np.sqrt((n*n+(n+1)**2)/2)
    U=np.pi**2*(2*n+1)/2
    klo,khi=np.array(cfg["frequency_ratios"])*y0
    result=[]
    for gap in cfg["gaps_in_slab_widths"]:
        d=1+gap
        values=one_test(np.linspace(klo,khi,16385),U,d)
        refined=one_test(np.linspace(klo,khi,32769),U,d)
        np.testing.assert_allclose(values,refined,atol=2e-9,rtol=0.)
        refl,vx,vy,cr,ci,ind,lo=refined
        result.append({"free_gap_over_L":gap,"P_reflect_given_steered":refl,
            "P_steered_and_reflected_per_launched_purified_pair":float(steer)*refl,
            "shared_carrier_conditional_Q_quadratures":[vx,vy],
            "independent_carriers_conditional_Q_quadratures":[0,0],
            "shared_no_postselection_Q_quadratures":[cr,ci],
            "independent_no_postselection_Q_quadratures":[ind,0],
            "signed_real_lower_over_known_band":lo})
    return compact({"round":2524,"steering":["plus_X and 0000, two addresses",
             "old purification must be accessible"],"source_denominators":ds,
            "P_joint_steering_success":float(steer),"exact_steering_fraction":str(steer),
            "uniform_wavenumber_packet":True,"results":result})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    data=run()
    out=HERE/"independent_results.json"
    buf=(json.dumps(data,sort_keys=True,indent=2)+"\n").encode()
    if check:
        assert json.loads(out.read_bytes())==data
    else:
        out.write_bytes(buf)
    print("2524 independent",hashlib.sha256(buf).hexdigest()[:12])
