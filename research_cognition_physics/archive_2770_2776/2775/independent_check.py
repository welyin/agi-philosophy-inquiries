"""Finite-volume spherical current tests without imposing field equations on the metric."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def rule(a, b, n=54):
    x, w=np.polynomial.legendre.leggauss(n)
    return (a+b)/2+(b-a)*x/2, w*(b-a)/2


def metric(u, v, flat_clock=False):
    sigma=0*u+0*v if flat_clock else .13*u*v+.18*np.sin(1.2*v)
    radius=3+.45*v-.12*u+.035*u*v
    return sigma, radius


def clean(x):
    return round(float(x),10) if abs(x)>5e-11 else 0.0


def stream():
    v, wq=rule(.15,1.3)
    u0=.9
    us=.10+.23*v
    sa,_=metric(us,v)
    proper=np.sqrt(2*.23)*np.exp(sa)
    uvel=1/proper
    sg,r=metric(u0,v)
    kv=1.17*np.exp(-2*sg)
    weight=1+.35*np.sin(1.3*v)
    results=[]
    for shape in [np.exp(-14*(v-.35)**2),np.exp(-14*(v-1.13)**2)]:
        paid=shape/(shape@wq)
        conserved_amplitude=paid/(4*np.pi*uvel)
        Tvv=conserved_amplitude/r**2
        surface=(4*np.pi*r*r*weight*kv*Tvv)@wq
        weighted_bill=(paid*weight*kv*proper)@wq
        assert abs(surface-weighted_bill)<2e-13
        results.append([clean(paid@wq),clean(surface),clean(weighted_bill)])
    assert abs(results[0][1]-results[1][1])>.01
    return results


def balance(flat_clock):
    us,wu=rule(.1,.91)
    vs,wv=rule(.15,1.3)
    u,v=us[:,None],vs[None,:]
    sigma,r=metric(u,v,flat_clock)
    # Radial electric stress in an empty shell: density P∝r^-4,
    # radial pressure -P and both transverse pressures +P. It is conserved
    # for an arbitrary spherical metric, regardless of the Einstein equations.
    P=.72/r**4
    if flat_clock:
        B=np.ones_like(v)
        deriv=np.zeros_like(v)
        sv=np.zeros_like(r)
    else:
        B=1+.31*v*v
        deriv=.62*v
        sv=.13*u+.216*np.cos(1.2*v)
    rv=.45+.035*u
    measure=4*np.pi*np.exp(2*sigma)*r*r
    orbit=measure*2*P*(B*sv+deriv/2)
    angle=-measure*2*P*B*rv/r
    terms=np.array([wu@orbit@wv,wu@angle@wv])

    def boundary(s):
        sig, rad=metric(us,s,flat_clock)
        multiplier=1 if flat_clock else 1+.31*s*s
        return wu@(4*np.pi*np.exp(2*sig)*rad**2*(.72/rad**4)*multiplier)
    flux=boundary(1.3)-boundary(.15)
    assert abs(terms.sum()-flux)<1e-12 and abs(terms[1])>.05
    if flat_clock:
        assert terms[0]==0
    return {"orbit_term":clean(terms[0]),"tangential_term":clean(terms[1]),"boundary":clean(flux)}


def evaluate():
    return {"round":2775,"per_profile_paid_surface_and_weighted_bill":stream(),
            "conserved_electric_stress_variable_weight":balance(False),
            "sole_tangential_term_constant_null_weight":balance(True)}


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--check",action="store_true")
    check=arg.parse_args().check
    raw=(json.dumps(evaluate(),indent=2)+"\n").encode()
    file=HERE/"independent_results.json"
    if check:
        assert raw==file.read_bytes()
    else:
        file.write_bytes(raw)
    print("2775 independent",hashlib.sha256(raw).hexdigest()[:12])
