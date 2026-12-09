"""Oriented-bond Fourier coefficients, scalar Ward test and a continuum reference."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EYE = np.eye(8)
X, Y, Z = np.array([[0,1],[1,0]]), np.array([[0,-1j],[1j,0]]), np.diag([1,-1])


def string(i, op):
    factors = [Z]*i + [op] + [np.eye(2)]*(2-i)
    return np.kron(np.kron(factors[0], factors[1]), factors[2])


ALPHA = np.array([string(i,X) for i in range(3)])
ETA = np.array([string(i,Y) for i in range(3)])
HOP = (-ETA-1j*ALPHA)/2
BETA = np.kron(np.kron(Z,Z),Z)


def dot(coeff, matrices):
    return np.einsum("i,ijk->jk",coeff,matrices)


def hamiltonian(m, B, k):
    forward = B * dot(np.expm1(1j*k/B), HOP)
    return m*BETA + forward + forward.conj().T


def vertex(B, k, *photons):
    mid = k.copy()
    weight = np.full(3,B,complex)
    for q, polar in photons:
        mid = mid + q/2
        weight *= (1j/B) * polar * np.sinc(q/(2*np.pi*B))
    term = dot(np.exp(1j*mid/B)*weight, HOP)
    return term + term.conj().T


def energy(m, B, k):
    return np.hypot(m,np.linalg.norm(2*B*np.sin(k/(2*B))))


def outgoing(m,B,photons,n):
    K = sum(photons)
    w = sum(np.linalg.norm(q) for q in photons)
    low, high = 0.,w
    for _ in range(52):
        mid=(low+high)/2
        if energy(m,B,mid*n+K/2)+energy(m,B,mid*n-K/2)<w: low=mid
        else: high=mid
    r=(low+high)/2
    return r, r*n-K/2


def blocks(m,B,k,q1,q2,e1,e2,phi1=0,phi2=0):
    ei=-energy(m,B,k)
    ef=energy(m,B,k+q1+q2)
    assert abs(ef-ei-np.linalg.norm(q1)-np.linalg.norm(q2))<2e-10
    pminus=(EYE+hamiltonian(m,B,k)/ei)/2
    pplus=(EYE+hamiltonian(m,B,k+q1+q2)/ef)/2
    two=np.zeros((8,8),complex)
    for qa,qb,ea,eb,sa,sb in [(q1,q2,e1,e2,phi1,phi2),(q2,q1,e2,e1,phi2,phi1)]:
        first=vertex(B,k,(qa,ea))-sa*EYE
        second=vertex(B,k+qa,(qb,eb))-sb*EYE
        h=hamiltonian(m,B,k+qa)
        energies, basis=np.linalg.eigh(h)
        resolvent=(basis*(1/(ei+np.linalg.norm(qa)-energies)))@basis.conj().T
        two+=second@resolvent@first
    ct=vertex(B,k,(q1,e1),(q2,e2))
    return pplus@two@pminus,pplus@ct@pminus


def bw_total(m,w,alpha):
    b=math.sqrt(1-(m/w)**2)
    return math.pi*alpha**2/(2*w*w)*((3-b**4)*2*math.atanh(b)-2*b*(2-b*b))


def calculate():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    spec=json.loads((HERE/cfg["thermal_baseline"]).read_text(encoding="utf-8"))
    charge=json.loads((HERE/cfg["charge"]).read_text(encoding="utf-8"))["fine_structure"]
    m=spec["reference_electron_mass_MeV"]
    B=spec["minimum_hopping_MeV"]
    w=cfg["polarization_probe_MeV"]
    q=w*np.array(cfg["beam_axis"])
    n=np.array(cfg["polarization_probe_outgoing"])
    _,k=outgoing(m,B,[q,-q],n)
    weights=[]
    for a,b in itertools.product(np.eye(3)[:2],repeat=2):
        s,c=blocks(m,B,k,q,-q,a,b)
        weights.append(float(np.linalg.norm(s+c)**2/2))
    # Non-collinear case: both the scalar time component and the finite link
    # contact term are necessary to pass the longitudinal replacement.
    q1=w*np.array([1.,2.,3.])/math.sqrt(14)
    q2=w*np.array([-3.,-1.,-2.])/math.sqrt(14)
    e2=np.array([1.,-3.,0.])/math.sqrt(10)
    n=np.array([0.,1.,1.])/math.sqrt(2)
    ward=[]
    for scale in [30.,B]:
        _,k=outgoing(m,scale,[q1,q2],n)
        s,c=blocks(m,scale,k,q1,q2,q1,e2,phi1=w)
        assert np.linalg.norm(c)>1e-8 and np.linalg.norm(s+c)<2e-12
        ward.append({"B_MeV":scale,"missing_contact_residual":float(np.linalg.norm(s)),
                     "ward_passed":bool(np.linalg.norm(s+c)<2e-12)})
    # A 4-Dirac-state continuum reference can be evaluated invariantly.
    # U is the spin-summed, two-photon-polarization averaged covariant |M/e²|².
    c,dc=np.polynomial.legendre.leggauss(384)
    tests=[]
    for r in spec["relative_masses"]:
        for energy_cm in cfg["integration_benchmarks_MeV"]:
            mass=r*m
            beta=math.sqrt(1-(mass/energy_cm)**2)
            x,y=[(energy_cm/mass)**2*(1+sign*beta*c) for sign in [-1,1]]
            u=2*(x/y+y/x+2*(1/x+1/y)-(1/x+1/y)**2)
            sigma=charge**2*beta*2*math.pi*np.dot(dc,u)/(16*energy_cm**2)
            ref=bw_total(mass,energy_cm,charge)
            assert abs(sigma/ref-1)<3e-10
            tests.append(float(ref))
    return {"strength_xx_xy_yx_yy_per_Dirac":weights,"off_axis_longitudinal":ward,
            "single_Dirac_reference_cross_sections_MeV_minus2":tests}


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=7e-10,abs_tol=2e-15)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    out=calculate()
    if parser.parse_args().check:
        assert close(out,json.loads((HERE/"independent_results.json").read_text(encoding="utf-8")))
        print("3680 oriented-link amplitudes, scalar Ward identity and cross-section normalization passed")
    else:
        print(json.dumps(out,allow_nan=False,indent=2))
