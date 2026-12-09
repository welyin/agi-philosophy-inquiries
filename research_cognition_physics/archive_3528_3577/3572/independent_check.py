"""Exact threshold countermodels for a localized virtual transfer on the square lattice."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np

HERE=Path(__file__).resolve().parent
CHANNELS=("one","even","odd","hard")


def g0(s):
    a=1.
    b=math.sqrt(s)*math.sqrt(s+8)/(s+4)
    for _ in range(32):
        a,b=(a+b)/2,math.sqrt(a*b)
        if abs(a-b)<3e-16*a:
            break
    return 1/((s+4)*a)


def green(s,channel):
    v=g0(s)
    d=(1-s*v)/4
    return {"one":v,"even":2*v-d,"odd":d,"hard":2*d-d*d/v}[channel]


def binding(g,channel):
    threshold={"one":0.,"even":0.,"odd":2.,"hard":math.sqrt(2)}[channel]
    if g<=threshold:
        return 0.
    lo,hi=-630.,math.log(2+g)
    for _ in range(130):
        middle=(lo+hi)/2
        s=math.exp(middle)
        if g*g*green(s,channel)>1+s:
            lo=middle
        else:
            hi=middle
    value=math.exp((lo+hi)/2)
    assert abs(g*g*green(value,channel)-1-value)<1e-12
    return value


def direct_torus(side,g,channel):
    n=side**2
    h=np.eye(n)*4
    for i in range(side):
        for j in range(side):
            site=i*side+j
            for x,y in ((1,0),(-1,0),(0,1),(0,-1)):
                h[site,(i+x)%side*side+(j+y)%side]-=1
    w=np.zeros(n)
    w[side]=1
    if channel in ("even","odd"):
        w[0]=1 if channel=="even" else -1
        w/=math.sqrt(2)
    if channel in ("hard","reflect"):
        h=h[1:,1:]
        w=w[1:]
        if channel=="reflect":
            h-=np.diag(h.sum(axis=1))
    full=np.zeros((len(w)+1,len(w)+1))
    full[:-1,:-1]=h
    full[-1,-1]=1
    full[-1,:-1]=full[:-1,-1]=g*w
    e,vec=np.linalg.eigh(full)
    s=float(-e[0])
    closed=vec[-1,0]**2
    if s>1e-9 and channel!="reflect":
        p=np.arange(side)*2*math.pi/side
        xi,yi=np.meshgrid(p,p)
        z=np.mean(1/(s+4-2*np.cos(xi)-2*np.cos(yi)))
        diff=(1-s*z)/4
        gd={"one":z,"even":2*z-diff,"odd":diff,"hard":2*diff-diff*diff/z}[channel]
        assert abs(1+s-g*g*gd)<8e-11
    return dict(side=side,channel=channel,coupling=g,lowest_energy=float(e[0]),
                record_probability=closed)


def calculate():
    rows=[]
    for g in (.75,1.,1.5,2.25):
        row={"g":g}
        for name in CHANNELS:
            s=binding(g,name)
            row[name]=dict(binding=s,axis_decay_length=1/(2*math.asinh(math.sqrt(s)/2)) if s else None)
        rows.append(row)
    return dict(hop=1,record_gap=1,normalized_two_arms=True,infinite=rows,
                finite=[direct_torus(n,g,c) for n in (8,12) for g in (1.,2.25)
                        for c in (*CHANNELS,"reflect")])


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    elif isinstance(a,str) or a is None:
        assert a==b
    else:
        assert math.isclose(a,b,rel_tol=5e-8,abs_tol=2e-12),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    path=HERE/"independent_results.json"
    result=calculate()
    if parser.parse_args().check:
        compare(result,json.loads(path.read_text(encoding="utf8")))
        print("3572 square threshold, equal-budget path signs, hard versus reflecting wall verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
