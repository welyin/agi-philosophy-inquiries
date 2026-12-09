import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "independent_results.json"

from math import factorial, pi, sqrt


def evaluate(cfg, angle, hold, nodes):
    a, s, mass, k = cfg["width"], cfg["zero_point_width"], cfg["relative_mass"], cfg["mid_momentum"]
    q=np.array([0.,0.,cfg["transfer"]])
    phi=np.deg2rad(angle)
    K=k*np.array([np.cos(phi),np.sin(phi),0.])
    eye=np.eye(3)
    plus=(np.outer(eye[0],eye[0])-np.outer(eye[1],eye[1]))/sqrt(2)
    cross=(np.outer(eye[0],eye[1])+np.outer(eye[1],eye[0]))/sqrt(2)
    u=hold/(2*mass)
    base=a*a+s*s/2
    A=base+1j*u
    pref=sqrt(2)*s**2*np.exp(-a*a*(q@q)/4-1j*u*(K@K))
    exact=[]
    direct=[]
    z,w=np.polynomial.hermite.hermgauss(nodes)
    mesh=np.stack(np.meshgrid(z,z,z,indexing="ij"),axis=-1)/a
    ww=np.einsum("i,j,k->ijk",w,w,w)/pi**1.5
    # Relative kinetic phase and products of the two independently applied cosine kicks.
    phase=np.exp(-1j*u*np.sum((K+mesh)**2,axis=-1))
    for E in (plus,cross):
        form=np.einsum("...i,ij,...j->...",mesh,E,mesh)
        other=(q/2)@E@(q/2)*np.exp(-s*s*(q@q)/8)
        ref=-sqrt(2)*s*s*np.exp(-a*a*(q@q)/4)*np.sum(
            ww*phase*(other+form*np.exp(-s*s*np.sum(mesh**2,axis=-1)/2)))
        closed=pref*(a*a/A)**1.5*np.exp(-u*u*(K@K)/A)*u**2*(K@E@K)/A**2
        np.testing.assert_allclose(ref,closed,atol=4e-11)
        direct.append([ref.real,ref.imag])
        exact.append([closed.real,closed.imag])
    return dict(angle=angle,hold=hold,quadrature=direct,
                formula=exact,channel_weights=[abs(complex(*v))**2 for v in direct])


def compute(cfg):
    rows=[evaluate(cfg,angle,hold,cfg["nodes"]) for angle in cfg["angles"] for hold in (0.,2*pi)]
    for row in rows:
        refined=evaluate(cfg,row["angle"],row["hold"],cfg["nodes"]+8)
        np.testing.assert_allclose(row["quadrature"],refined["quadrature"],atol=4e-11)
    return dict(rows=rows,impulse_order=2)

def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key], saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for x, y in zip(actual, saved):
            compare(x, y)
    else:
        np.testing.assert_allclose(actual, saved, rtol=2e-7, atol=1e-8)


if __name__ == "__main__":
    result = compute({"width":1,"zero_point_width":0.6,"relative_mass":7,"mid_momentum":0.84,"transfer":0.72,"angles":[0,22.5,45],"nodes":32})
    output = HERE / OUTPUT
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
