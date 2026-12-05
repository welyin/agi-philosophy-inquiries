"""Recover the axially sampled poles of a physical two-field material."""
import argparse
from fractions import Fraction as F
import hashlib
import itertools
import json
import math
from pathlib import Path
import runpy

import numpy as np

HERE=Path(__file__).resolve().parent
STAGE=HERE.parent
CFG=json.loads((HERE/"inputs.json").read_bytes())["calibration"]
OUT=HERE/"results.json"
PREC=10**22


def frac(v):
    return F(str(v))


def box(v, error=0):
    x, dx=frac(v),frac(error)
    return (x-dx,x+dx)


def plus(a,b):
    return (a[0]+b[0],a[1]+b[1])


def minus(a,b):
    return (a[0]-b[1],a[1]-b[0])


def times(a,b):
    vals=[x*y for x in a for y in b]
    return min(vals),max(vals)


def divide(a,b):
    if b[0]<=0<=b[1]:
        raise ValueError("uninformative interval for the denominator")
    return times(a,(1/b[1],1/b[0]))


def root(a):
    if a[0]<0:
        raise ValueError("candidate is outside the positive mass/dispersion range")
    ix=[math.isqrt((v*PREC**2).numerator//(v*PREC**2).denominator) for v in a]
    return F(ix[0],PREC),F(ix[1]+1,PREC)


def sq(a):
    return (0 if a[0]<=0<=a[1] else min(v*v for v in a),max(v*v for v in a))


def intersect(a,b):
    return max(a[0],b[0]),min(a[1],b[1])


def predict(param,t):
    offset, intercept, slope=param
    return plus(offset,root(plus(intercept,times(box(t),slope))))


def from_three(measured,trip):
    x=[n*n for n in trip]
    y=[measured[n] for n in trip]
    weights=[x[1]-x[2],x[2]-x[0],x[0]-x[1]]
    num=den=box(0)
    for w,v in zip(weights,y):
        num=plus(num,times(box(w),sq(v)))
        den=plus(den,times(box(2*w),v))
    offset=divide(num,den)
    slope=divide(minus(sq(minus(y[2],offset)),sq(minus(y[0],offset))),box(x[2]-x[0]))
    intercept=minus(sq(minus(y[0],offset)),times(box(x[0]),slope))
    return offset,intercept,slope


def certify(measured):
    good={}
    for four in itertools.combinations(range(5),4):
        boxes=[]
        for trip in itertools.combinations(four,3):
            try:
                boxes.append(from_three(measured,trip))
            except ValueError:
                continue # An indefinite denominator delivers no constraint.
        assert boxes
        bound=[(max(val[j][0] for val in boxes),min(val[j][1] for val in boxes)) for j in range(3)]
        if any(l>u for l,u in bound) or bound[1][1]<=0 or bound[2][1]<=0:
            continue
        assert bound[1][0]>0 and bound[2][0]>0
        for n in four:
            overlap=intersect(predict(bound,n*n),measured[n])
            if overlap[0]>overlap[1]:
                break
        else:
            good[four]=bound
    return good


def as_float(a):
    scale=10**10
    return [math.floor(a[0]*scale)/scale,math.ceil(a[1]*scale)/scale]


def run():
    spec=json.loads((STAGE/"1865/results.json").read_bytes())
    k=spec["static"]["K"]
    fixture=json.loads((STAGE/"1859/inputs.json").read_bytes())["radii"]
    m_g=json.loads((STAGE/"1859/results.json").read_bytes())["outer_placement"]["intermediate_mass"]
    assert abs(k-math.sqrt((1-2*m_g/fixture["outer"])/(1-2*m_g/fixture["inner"])))<1e-11
    matrix=np.array(runpy.run_path(str(STAGE.parent/"archive_1281_1287/1287/check.py"))["MASS"],float)
    light, heavy=np.sqrt(np.linalg.eigvalsh(matrix))
    assert np.allclose([light,heavy],[1.,2.])
    gain,offset=CFG["return_gain"],CFG["return_offset"]
    h=gain*k
    ell=k*CFG["old_x_period_over_2pi"]
    mass=light/k
    def line(n,m):
        return offset+2*h*math.sqrt(m*m+(n/ell)**2)
    clean=[line(n,mass) for n in range(5)]
    catalog=[round(v,9) for v in clean]
    bad=CFG["corrupted_port_n"]
    catalog[bad]+=CFG["corrupt_by"]
    intervals=[box(v, CFG["per_frequency_absolute_error"]) for v in catalog]
    good=certify(intervals)
    assert list(good)==[tuple(n for n in range(5) if n!=bad)]
    b,aa,cc=next(iter(good.values()))
    hm=divide(root(aa),box(2))
    hl=divide(root(cc),box(2))
    ruler=box(ell,CFG["independent_outer_axial_length_error"])
    clock=box(k,CFG["independent_clock_K_error"])
    clock_gain=times(hl,ruler)
    physical_m=divide(hm,clock_gain)
    physical_gain=divide(clock_gain,clock)
    # Rival: the very same shift in squared mass for both modes, fixed by the light line.
    common_heavy=times(box(heavy/light),hm)
    split=heavy**2-light**2
    additive_heavy=root(plus(sq(hm),times(box(split),sq(clock_gain))))
    hold={}
    for n in (0,1):
        a=plus(b,times(box(2),root(plus(sq(common_heavy),times(box(n*n),sq(hl))))))
        z=plus(b,times(box(2),root(plus(sq(additive_heavy),times(box(n*n),sq(hl))))))
        a=plus(a,box(0,CFG["per_frequency_absolute_error"]))
        z=plus(z,box(0,CFG["per_frequency_absolute_error"]))
        assert a[1]<z[0]
        hold[str(n)]={"common_factor":as_float(a),"common_additive_mass_squared":as_float(z),
                      "separation_after_measurement_budget":float(z[0]-a[1])}

    # With only four contacts and one fault, two positive dispersions explain the same report.
    alt_b=offset+json.loads((HERE/"inputs.json").read_bytes())["four_port_offset_change"]
    alt_a=(clean[0]-alt_b)**2
    alt_c=(clean[1]-alt_b)**2-alt_a
    alt=[alt_b+math.sqrt(alt_a+alt_c*n*n) for n in range(4)]
    witness=clean[:3]+[alt[3]]
    for l in (clean[:4],alt):
        assert sum(abs(s-t)>1e-9 for s,t in zip(l,witness))==1
    # Allowed parameter transformations leave *all* pole-only readings invariant.
    for scale,clock_drift in [(1.1,1.02),(.9,.97)]:
        gamma2=scale*gain/clock_drift
        for n in range(8):
            rival=offset+2*gamma2*clock_drift*k*math.sqrt((mass/scale)**2+(n/(scale*ell))**2)
            assert abs(rival-line(n,mass))<1e-12

    return {"original_K":k,"old_mass_squared_eigenvalues":[light**2,heavy**2],
            "clean_light_axis_return":[round(v,9) for v in clean],"received":[round(v,9) for v in catalog],
            "four_contact_rival":{"other_offset":alt_b,"other_A_C":[alt_a,alt_c],
                                  "mixed_report":[round(x,9) for x in witness]},
            "compatible_four_contact_subsets":[list(v) for v in good],
            "enclosed":{"offset":as_float(b),"gamma_K_m":as_float(hm),"gamma_K_over_length":as_float(hl),
                        "outer_mass":as_float(physical_m),"joint_gain_clock":as_float(clock_gain),
                        "return_gain":as_float(physical_gain)},
            "unused_heavy_lines_with_budgets":hold,"ruler_length":ell,"mass_benchmark":mass}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    answer=run()
    if check:
        if answer!=json.loads(OUT.read_bytes()):
            raise SystemExit("1867 main mismatch")
    else:
        with OUT.open("x",encoding="utf-8",newline="\n") as stream:
            stream.write(json.dumps(answer,indent=2)+"\n")
    print("1867 main PASS",hashlib.sha256(OUT.read_bytes()).hexdigest()[:12])

