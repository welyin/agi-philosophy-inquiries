"""Tree-level two-photon absorption of the eight colocated bands, per Dirac copy."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def site_matrices():
    x = np.array([[0, 1], [1, 0]])
    y = np.array([[0, -1j], [1j, 0]])
    z = np.diag([1, -1])
    identity = np.eye(2)
    def product(a, b, c):
        return np.kron(a, np.kron(b, c))
    def matrices(end):
        return [product(*([z]*i + [end] + [identity]*(2-i))) for i in range(3)]
    return np.array(matrices(x) + matrices(y) + [product(z, z, z)])


GAMMA = site_matrices()
EYE = np.eye(8)


def hamiltonian(p, mass, B):
    # Stable even at large B. Physical p and B are both in MeV.
    a = p/B
    linear = p*np.sinc(a/np.pi)
    reverse = p*np.sin(a/2)*np.sinc(a/(2*np.pi))
    coeff = np.column_stack((linear, reverse, np.full(len(p), mass)))
    return np.einsum("nj,jab->nab", coeff, GAMMA), np.sum(coeff**2, axis=1)


def response(directions, w, mass, B):
    radius0 = math.sqrt((w-mass)*(w+mass))
    radius = np.full(len(directions), radius0)
    for _ in range(4):
        arg = radius[:,None]*directions/(2*np.pi*B)
        radius = radius0/np.linalg.norm(directions*np.sinc(arg), axis=1)
    p = radius[:,None]*directions
    h, energy2 = hamiltonian(p, mass, B)
    assert np.allclose(energy2,w*w,rtol=4e-14,atol=1e-15)
    plus, minus = (EYE+h/w)/2, (EYE-h/w)/2
    q = np.array([0,0,w])
    propagators = []
    for shift in (q, -q):
        hm, e2 = hamiltonian(p+shift, mass, B)
        propagators.append(-hm/e2[:,None,None])
    vertex, curvature = [], []
    for axis in (0,1):
        a = (p[:,axis]/B)[:,None,None]
        vertex.append(GAMMA[axis]*np.cos(a)+GAMMA[axis+3]*np.sin(a))
        curvature.append((-GAMMA[axis]*np.sin(a)+GAMMA[axis+3]*np.cos(a))/B)
    strengths = []
    for a,b in ((0,0),(0,1),(1,0),(1,1)):
        amp = vertex[b]@propagators[0]@vertex[a]+vertex[a]@propagators[1]@vertex[b]
        if a==b:
            amp += curvature[a]
        projected = plus@amp@minus
        strengths.append(np.sum(abs(projected)**2,axis=(1,2))/2)
    radial_speed = np.sum(directions*p*np.sinc(p/(np.pi*B)),axis=1)/w
    return np.array(strengths),radius**2/radial_speed


def integrated(w,m,B,alpha,order):
    u, weight = np.polynomial.legendre.leggauss(order)
    phi = 2*np.pi*np.arange(8)/8
    transverse = np.sqrt(1-u*u)[:,None]
    direction = np.stack(np.broadcast_arrays(transverse*np.cos(phi),transverse*np.sin(phi),u[:,None]),axis=-1)
    strengths, measure = response(direction.reshape(-1,3),w,m,B)
    integrand = (strengths.mean(axis=0)*measure).reshape(len(u),len(phi))
    return float(alpha**2/(4*w*w)*(2*np.pi)*np.dot(weight,integrand.mean(axis=1)))


def breit_wheeler(w,m,alpha):
    b=math.sqrt(1-(m/w)**2)
    return math.pi*alpha**2/(2*w*w)*((3-b**4)*2*math.atanh(b)-2*b*(2-b*b))


def bounds(lo,hi,light,B):
    # All three masses satisfy m>=light and all points satisfy lo<=w<=hi.
    radial_factor=1/(1-(math.pi*hi/2/B)**2/24)
    shift=hi*(radial_factor-1)
    r=hi*radial_factor
    def symbol_error(p):
        return shift+p*p/(2*B)+p**3/(6*B*B)
    delta_P=symbol_error(r)/(2*lo)
    delta_R=symbol_error(r+hi)/light**2
    delta_A=2*(delta_R+2*r/(B*light))+1/B
    abs_rms=2*(delta_A+4*delta_P/light)
    density_ratio=radial_factor/(1-r*r/(6*B*B))
    rel=hi*abs_rms
    return dict(ratio_lower=(1-rel)**2,ratio_upper=density_ratio*(1+rel)**2,
                sandwich_RMS_error_MeV_inv=abs_rms,relative_amplitude_error=rel)


def calculate():
    cfg=read(HERE/"inputs.json")
    old=read(HERE/cfg["thermal_baseline"])
    alpha=read(HERE/cfg["charge"])["fine_structure"]
    B=old["minimum_hopping_MeV"]
    masses=[old["reference_electron_mass_MeV"]*r for r in old["relative_masses"]]
    lo,hi=cfg["photon_energy_window_MeV"]
    certificate=bounds(lo,hi,masses[0],B)
    assert certificate["ratio_lower"]>cfg["matching_target_ratio"]
    rows=[]
    for w in cfg["integration_benchmarks_MeV"]:
        for m in masses:
            benchmark=breit_wheeler(w,m,alpha)
            val=integrated(w,m,B,alpha,256)
            assert abs(val/benchmark-1)<2e-9
            rows.append(dict(w_MeV=w,m_MeV=m,sigma_tree_per_copy_MeV_inv2=val,
                             continuum_MeV_inv2=benchmark,ratio=val/benchmark))
    n=np.array([cfg["polarization_probe_outgoing"]])
    w=cfg["polarization_probe_MeV"]
    return dict(certificate=certificate,unpolarized=rows,
                holdout_xx_xy_yx_yy_MeV_inv2=response(n,w,masses[0],B)[0][:,0].tolist(),
                corresponding_continuum=response(n,w,masses[0],np.inf)[0][:,0].tolist())


def agrees(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(agrees(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(agrees(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-10,abs_tol=2e-22)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    out=calculate()
    if parser.parse_args().check:
        assert agrees(out,read(HERE/"results.json"))
        print("3680 CM on-shell tree rates and finite-window bounds verified")
    else:
        print(json.dumps(out,indent=2,allow_nan=False))
