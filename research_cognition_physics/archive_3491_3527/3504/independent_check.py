"""Finite source work of the actual shared links of thirteen four-site rings."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
AXES = np.eye(3,dtype=int)
PLANES = [(0,1),(0,2),(1,2)]


def face(origin, axes):
    i,j = axes
    return [(tuple(origin),i,1),(tuple(origin+AXES[i]),j,1),
            (tuple(origin+AXES[j]),i,-1),(tuple(origin),j,-1)]


def ring(hops, phases):
    h = np.zeros((4,4),complex)
    for i in range(4):
        value = -hops[i%2]*np.exp(1j*phases[i])
        j = (i+1)%4
        h[j,i],h[i,j] = value,value.conjugate()
    return h


def prep(h,temperature):
    e,v = np.linalg.eigh(h)
    if temperature==0:
        return np.outer(v[:,0],v[:,0].conj()),e[0]
    w = np.exp(-(e-e[0])/temperature)
    return (v*(w/sum(w)))@v.conj().T,e[0]-temperature*np.log(sum(w))


def gate(hops, phases, temp, hold):
    blank = ring(hops,np.zeros(4))
    loaded = ring(hops,phases)
    rho,f0 = prep(blank,temp)
    _,f1 = prep(loaded,temp)
    e,v = np.linalg.eigh(loaded)
    u = (v*np.exp(-1j*e*hold))@v.conj().T
    final = u@rho@u.conj().T
    on = np.trace((loaded-blank)@rho).real
    off = np.trace((blank-loaded)@final).real
    absorbed = np.trace(blank@(final-rho)).real
    assert abs(on+off-absorbed)<2e-13 and absorbed>=-1e-12
    return np.array([f1-f0,on,off,absorbed])


def finite_source(strain,temp):
    length = np.exp([strain,-strain,0.])
    t = np.exp(-1.89079140977*(length-1))
    flux = .64
    hold = 1.7
    origin = np.zeros(3,dtype=int)
    flux_edges = {(loc,axis):orientation*flux/4 for loc,axis,orientation in face(origin,(0,1))}
    counts = np.zeros(3,dtype=int)
    totals = np.zeros((3,4))
    naive = np.zeros(4)
    for o in itertools.product(range(-1,2),repeat=3):
        for p,axes in enumerate(PLANES):
            phase = np.array([sign*flux_edges.get((loc,ax),0.) for loc,ax,sign in face(np.array(o),axes)])
            if not np.any(phase):
                continue
            hops = t[list(axes)]
            out = gate(hops,phase,temp,hold)
            counts[p] += 1
            totals[p] += out
            naive += gate(hops,np.full(4,sum(phase)/4),temp,hold)
            if o==(0,0,0) and p==0:
                center = out
    assert list(counts)==[5,4,4]
    assert abs(totals[:,0].sum()-naive[0])<2e-13
    tx,ty = t[:2]
    s,d = tx+ty,tx-ty
    angle = flux/4
    pole = np.hypot(s*np.cos(angle),d*np.sin(angle))
    if temp==0:
        assert abs(center[0]-(s-pole))<2e-14
        assert abs(center[-1]-2*s*(d*np.sin(angle)*np.sin(pole*hold)/pole)**2)<2e-13
    uniform = []
    chis = []
    for i in range(2):
        a = .22*length[i]
        v = np.zeros(4)
        v[i],v[i+2] = a,-a
        measured = gate(t[:2],v,temp,hold)
        population = (1 if temp==0 else np.tanh(t[i]/temp))
        exact = 2*t[i]*np.sin(a)**2*np.sin(t[i]*hold)**2*population
        assert max(abs(measured[[0,3]]-np.array([0,exact])))<2e-13
        chis.append(length[i]**2*population/(4*t[i]))
        uniform.append(measured.tolist())
    # Bare clamped zero-temperature flux derivative via a symmetric source.
    dflux = .002
    curvature = 2*gate(t[:2],np.full(4,dflux/4),temp,hold)[0]/dflux**2
    if temp==0:
        from_electric = 1/(16*sum(chis/length[:2]**2))
        assert abs(curvature-from_electric)<1e-8
    return dict(strain=strain,T=temp,hoppings=t.tolist(),electric_gap=(2*t[:2]).tolist(),
                alpha_xy_ring=chis,magnetic_flux_curvature=curvature,
                uniform_A_xy_ring=uniform,marked_ring=center.tolist(),
                thirteen_rings_by_plane=totals.tolist(),all_thirteen=totals.sum(axis=0).tolist(),
                independent_equal_circulation_pulses=naive.tolist())


def run():
    return dict(amplitudes=dict(physical_uniform_A=.22,central_flux=.64,hold=1.7,T0_hopping=1),
                columns=["quasistatic_free_energy","switch_on_work","switch_off_work","closed_pulse_work"],
                plane_counts={"xy":5,"xz":4,"yz":4},
                rows=[finite_source(u,t) for u in (0.,.12,-.12) for t in (0.,.65)])


def close(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(close(x[k],y[k]) for k in x)
    if isinstance(x,list):
        return len(x)==len(y) and all(close(a,b) for a,b in zip(x,y))
    if isinstance(x,str): return x==y
    return math.isclose(x,y,abs_tol=3e-9,rel_tol=2e-8)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    value = run()
    path = HERE/"independent_results.json"
    if parser.parse_args().check:
        assert close(value,json.loads(path.read_bytes()))
        print("3504 independent OK: transverse dipoles, closed source circuit and thirteen-face work sum")
    else:
        path.write_text(json.dumps(value,indent=2)+"\n",encoding="utf8")
