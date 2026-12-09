"""Mobile support on a strained edge of a continuously retained four-site charged ring."""
import argparse
import json
from math import exp, lgamma, log, sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def solve(cfg, mass, cutoff, beta):
    t, omega, kappa = (cfg[k] for k in ("hopping","oscillator_angular_frequency","force_slope"))
    duration, angle = np.pi*cfg["interval_in_pi"], np.pi*cfg["alpha_in_pi"]
    annihilate = np.diag(np.sqrt(np.arange(1,cutoff)),k=1)
    x0 = 1/sqrt(2*mass*omega)
    pos = x0*(annihilate + annihilate.T)
    mom = 1j*(annihilate.T - annihilate)/(2*x0)
    oscillator = np.diag(omega*(np.arange(cutoff)+.5))
    forward = np.roll(np.eye(4),1,axis=0)
    ring = -t*(forward + forward.T)
    bond = np.zeros((4,4)); bond[1,2] = bond[2,1] = 1
    local_forward = np.zeros_like(bond); local_forward[2,1] = 1
    eye, space = np.eye(cutoff),np.eye(4)
    h = np.kron(ring,eye)+np.kron(space,oscillator)+kappa*np.kron(bond,pos)
    # Flux couples also to the strain-dependent hopping. Current is -dH/dphi.
    current = (1j/4)*(t*np.kron(forward-forward.T,eye)
                        -kappa*np.kron(local_forward-local_forward.T,pos))
    pure_current = 1j*t*np.kron(forward-forward.T,eye)/4
    qfull,pfull = np.kron(space,pos),np.kron(space,mom)
    force = -kappa*np.kron(bond,eye)
    kicky = np.repeat(np.exp(-1j*angle*(np.array([0,0,1,1])-.5)),cutoff)
    energies, vecs = np.linalg.eigh(h)
    phases = np.exp(-1j*duration*energies)
    propagator = (vecs*phases) @ vecs.conj().T
    gaps = energies[:,None]-energies[None,:]
    avg = duration*np.exp(.5j*duration*gaps)*np.sinc(duration*gaps/(2*np.pi))
    def integral(operator):
        return vecs @ ((vecs.conj().T @ operator @ vecs)*avg) @ vecs.conj().T
    eint, states = np.linalg.eigh(ring)
    populations = np.array([1.,0.,0.,0.]) if beta=="ground" else np.exp(-beta*(eint-eint[0]))
    populations /= populations.sum()
    initial = np.kron(states,np.eye(cutoff)[:,[0]])*np.sqrt(populations)
    def value(state, operator):
        return float(np.vdot(state,operator@state).real)
    int_force, int_spring = integral(force),integral(-mass*omega**2*qfull)
    out={}
    for sign in (-1,1):
        kickx = np.repeat(np.exp(-1j*sign*angle*(np.array([0,1,1,0])-.5)),cutoff)
        first = kickx[:,None]*initial
        pre = propagator@first
        second = kicky[:,None]*pre
        final = propagator@second
        work = value(first,h)-value(initial,h)+value(second,h)-value(pre,h)
        np.testing.assert_allclose(work,value(final,h)-value(initial,h),atol=4e-14)
        impulse = value(final,pfull)-value(second,pfull)
        edge, spring = value(second,int_force),value(second,int_spring)
        np.testing.assert_allclose(impulse,edge+spring,atol=1e-12)
        p = 1 if beta=="ground" else np.tanh(beta*t)
        clamped = kappa*(-p*np.pi+sign*p*p*np.sqrt(3))/(16*t)
        out[str(sign)]={"support_momentum_change":impulse,"impulse_from_mobile_ring":edge,
                        "impulse_from_trap":spring,"clamped_ring_impulse":clamped,
                        "end_current":value(final,current),"end_bare_current_component":value(final,pure_current),
                        "external_pulse_work":work}
    # L terms are needed to reach level L from the vacuum. The ladder-operator
    # Dyson bound applies before/after any instantaneous ring-only kicks.
    a = 2*x0*kappa*(2*duration)
    series = exp(cutoff*log(a)-.5*lgamma(cutoff+1))/(1-a/sqrt(cutoff+1))
    return out, 4*kappa*duration*series


def main():
    cfg = json.loads((HERE/"independent_inputs.json").read_bytes())
    out = {}
    lo,hi = cfg["number_cutoffs"]
    for mass in cfg["masses"]:
        out[str(mass)]={}
        for beta in cfg["initial_ring_inverse_temperatures"]:
            low,_=solve(cfg,mass,lo,beta)
            high,error=solve(cfg,mass,hi,beta)
            for sign in ("-1","1"):
                for name in high[sign]:
                    np.testing.assert_allclose(low[sign][name],high[sign][name],atol=1e-11)
            out[str(mass)][str(beta)]={"branches":high,"infinite_level_edge_impulse_error_bound":error}
    return out


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    else:
        np.testing.assert_allclose(a,b,rtol=2e-8,atol=3e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    values=main()
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        compare(values,json.loads(path.read_bytes()))
        print("3286 mobile support, driven ring currents, trap reaction and pulse work verified")
    else:
        path.write_text(json.dumps(values,indent=2)+"\n",encoding="utf8")
