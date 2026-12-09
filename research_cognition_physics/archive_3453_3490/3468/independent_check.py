"""Two finite, conserved integer densities with a quadratic and a particle-hole branch."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
TB,TF,RHO,V=.25,.75,.25,1.


def ring(size,wave_index=4):
    q=2*np.pi*wave_index/size
    omega_b=2*TB*(1-math.cos(q))
    k=2*np.pi*(np.arange(size)+.5)/size
    levels=-2*TF*np.cos(k)
    occ=levels<0
    assert sum(occ)==size//2
    gaps=[]
    for step in (-wave_index,wave_index):
        final=np.roll(levels,-step)
        gaps.extend((final[occ & (final>0)]-levels[occ & (final>0)]).tolist())
    omega=np.array([omega_b]+gaps)
    weights=np.array([RHO]+[1/(2*size)]*len(gaps))
    static=2*weights/omega
    chi=float(static.sum())
    m1=float(weights@omega)
    # Discrete spatial sum rule for hopping, checked independently of final-state enumeration.
    moment=RHO*omega_b+(math.cos(q)-1)*np.sum(levels[occ])/size
    assert abs(m1-moment)<2e-14
    time=2*np.pi/(V*q)
    step=-2*np.expm1(1j*omega*time).real*weights/omega
    fast=omega>=V*q
    assert np.all(fast[1:]) and not fast[0]
    return {"L":size,"wavelength":size/wave_index,"q":q,"flight_time":time,"omega_b":omega_b,
            "fermionic_gap_range":[min(gaps),max(gaps)],"chi":chi,"m1":m1,
            "fast_fraction":float(static[fast].sum()/chi),
            "fast_fraction_over_q2":float(static[fast].sum()/chi/q**2),
            "total_step_fraction":float(step.sum()/chi),"step_fraction_over_q2":float(step.sum()/chi/q**2),
            "moment_bound_at_flight":m1*time**2/chi,"F_readout_over_its_static":float(step[1:].sum()/static[1:].sum()),
            "necessary_half_time":math.sqrt(.5*chi/m1)}


def run():
    rows=[ring(n) for n in (64,128,256,512,1024)]
    c=2*TF
    fast=TB/(2*np.pi*RHO*c)
    flight=2*np.pi**2*TB**2/V**2 + (1-math.cos(2*np.pi*c/V))*fast
    assert abs(rows[-1]["fast_fraction_over_q2"]-fast)<2e-5
    assert abs(rows[-1]["step_fraction_over_q2"]-flight)<.001
    assert all(r["total_step_fraction"]<r["moment_bound_at_flight"] for r in rows)
    return {"fast_fraction_limit_over_q2":fast,"step_fraction_limit_over_q2":flight,"rings":rows}


def close(a,b):
    if isinstance(a,dict): return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list): return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=1e-11,rel_tol=4e-9)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    data=run()
    file=HERE/"independent_results.json"
    if p.parse_args().check:
        assert close(data,json.loads(file.read_text(encoding="utf-8")))
        print("3468 independent OK: sharp q^2 bound, integer charge, finite ring cross readout")
    else:
        file.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
