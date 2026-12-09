"""Occupied dormant ports of the three-material sample, connected in directed squares."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
P = json.loads((BASE/"inputs.json").read_text("utf8"))
OLD = json.loads((BASE/P["installation"]).read_text("utf8"))
SEA = json.loads((BASE/P["original_sea"]).read_text("utf8"))
SIGMA = (np.array([[0,1],[1,0]]), np.array([[0,-1j],[1j,0]]), np.diag([1,-1]))
XY = np.array(P["corner_positions"])
BONDS = ((0,1,0), (3,2,0), (0,3,1), (1,2,1))


def internal():
    r = OLD["internal_rung"]
    a,b,c = r["diagonal"],r["link_12"],math.sqrt(r["links_13_23_squared"])
    return np.array([[a,b,c],[b,a,c],[c,c,a]])


def hamiltonian(mirror, hops, axes=(0,1), flux=0., uniform_a=(0.,0.)):
    n = len(mirror)
    h = np.kron(np.diag([-1,1,-1,1]), np.kron(np.eye(2), mirror)).astype(complex)
    for initial, final, axis in BONDS:
        # The positive y link at x=1 has the additional phase flux.
        phase = uniform_a[axis] + (flux*XY[initial,0] if axis==1 else 0)
        intra = -1j * hops[axis] * np.exp(1j*phase) * np.kron(SIGMA[axes[axis]], np.eye(n))
        row = slice(2*n*final,2*n*(final+1))
        col = slice(2*n*initial,2*n*(initial+1))
        h[row,col] = intra
        h[col,row] = intra.conj().T
    return h


def halfsea(h):
    e,u = np.linalg.eigh(h)
    n = len(e)//2
    assert e[n-1]<0<e[n]
    return e,u[:,:n],u[:,n:]


def energy(d, hops, phi):
    s = d*d + sum(t*t for t in hops)
    b = 2*math.prod(hops)*math.sin(phi/2)
    return -2*(math.sqrt(s+b)+math.sqrt(s-b))


def current(d,hops,phi):
    s = d*d + sum(t*t for t in hops)
    a = math.prod(hops)
    b = 2*a*math.sin(phi/2)
    return -a*math.cos(phi/2)*(1/math.sqrt(s-b)-1/math.sqrt(s+b))


def face(d,hops):
    mir = np.array([[d]])
    h0 = hamiltonian(mir,hops)
    e,low,high = halfsea(h0)
    E = math.sqrt(d*d+sum(t*t for t in hops))
    assert np.allclose(e,[-E]*4+[E]*4)
    weights = []
    for axis in range(2):
        pos = np.repeat(XY[:,axis]-.5,2)
        weights.append(float(np.sum(abs(high.conj().T@(pos[:,None]*low))**2)))
    M = math.prod(hops)**2/E**3
    eps = [s/E for s in weights]
    assert np.allclose(eps,np.square(hops)/E**3) and abs(E*math.prod(weights)-M)<1e-12
    h = P["curvature_step"]
    data = []
    for phi in P["flux_tests"]:
        e_phi,occ,_ = halfsea(hamiltonian(mir,hops,flux=phi))
        assert abs(np.sum(e_phi[:4])-energy(d,hops,phi))<2e-13
        he = (hamiltonian(mir,hops,flux=phi+1e-5)-hamiltonian(mir,hops,flux=phi-1e-5))/(2e-5)
        src_current = -float(np.trace(occ.conj().T@he@occ).real)
        assert abs(src_current-current(d,hops,phi))<1e-10
        data.append(dict(flux=phi,stored_energy=float(np.sum(e_phi[:4])-np.sum(e[:4])),loop_current=src_current))
    curvature = 2*(np.sum(np.linalg.eigvalsh(hamiltonian(mir,hops,flux=h))[:4])-np.sum(e[:4]))/h**2
    assert abs(curvature-M)<5e-8
    return dict(rest_optical_line=2*E,dipole_line_weights_xy=weights,
                electric_xy=eps,magnetic=M,finite_curvature=curvature,flux=data)


def pulse(d,hops,hold):
    mirror = np.array([[d]])
    h0=hamiltonian(mirror,hops)
    a=P["electric_twist_pulse"]
    h1=hamiltonian(mirror,hops,uniform_a=(a,0))
    _,occ,emp=halfsea(h0)
    E=np.sqrt(d*d+sum(t*t for t in hops))
    evolved=(np.cos(E*hold)*occ-1j*np.sin(E*hold)/E*h1@occ)
    n=float(np.sum(abs(emp.conj().T@evolved)**2))
    def trace_on(state,operator):
        return float(np.trace(state.conj().T@operator@state).real)
    w1=trace_on(occ,h1-h0)
    w2=trace_on(evolved,h0-h1)
    work=trace_on(evolved,h0)-trace_on(occ,h0)
    assert max(abs(work-w1-w2),abs(work-2*E*n))<2e-13
    return dict(particles_above_sea=n,holes_below_sea=n,
                work_on=w1,work_off=w2,net_work=work)


def run():
    kappa=OLD["inverted_parallel_exchanges"]
    mirror=kappa*internal()
    mass=np.linalg.eigvalsh(internal())
    ds=kappa*mass
    strength=OLD["active_hopping"]/2
    hops=[strength,strength]
    rows=[face(d,hops) for d in ds]
    # The three internal materials coexist in the real, unrotated 24-port face.
    square_checks=[]
    for axes in P["faces"]:
        for phi in (0.,P["flux_tests"][2]):
            h=hamiltonian(mirror,hops,axes,phi)
            e,occ,_=halfsea(h)
            target=sum(energy(d,hops,phi) for d in ds)
            assert abs(np.sum(e[:12])-target)<2e-13
            square_checks.append(dict(axes=axes,flux=phi,energy_of_12_occupied=float(np.sum(e[:12]))))
    old_e,old_m,_=SEA["coexisting_three_e_M_ratio"]
    v2=OLD["active_hopping"]**2+2*OLD["relay_arm"]**2/(1+kappa)
    def load(t):
        a=sum(1/(ds*ds+2*t*t)**1.5)
        added_e,added_m=2*t*t*a,t**4*a
        return dict(t=t,added_electric=added_e,added_magnetic=added_m,
                    combined_speed_squared=(old_m+added_m)/(old_e+added_e),
                    field_matching_residual=(old_m+added_m)-v2*(old_e+added_e))
    lo,hi=math.sqrt(2*v2),5.
    assert load(lo)["field_matching_residual"]<0<load(hi)["field_matching_residual"]
    for _ in range(64):
        mid=(lo+hi)/2
        if load(mid)["field_matching_residual"]>0:
            hi=mid
        else:
            lo=mid
    match=load((lo+hi)/2)
    hold=2*np.pi/rows[0]["rest_optical_line"]
    pulse_rows=[pulse(d,hops,hold) for d in ds]
    assert pulse_rows[0]["particles_above_sea"]<1e-25
    return dict(masses=mass.tolist(),mirror_gaps=ds.tolist(),matter_target=v2,
                unchanged_sea_electric=old_e,unchanged_sea_magnetic=old_m,
                per_face=rows,physical_24_port_square=square_checks,
                original_gain=load(strength), face_pair_alternatives=[load(g*strength) for g in P["edge_gain_examples"]],
                matched_gain_counterfactual=match,matched_over_native_edge=match["t"]/strength,
                common_pulse_hold=hold,extra_pulse_per_xy_face=pulse_rows,
                unequal_edges_m0=face(ds[0],P["unmatched_axis_test"]))


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=2e-8,rel_tol=2e-9)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    result=run()
    path=BASE/"results.json"
    if p.parse_args().check:
        assert close(result,json.loads(path.read_text("utf8"))),"3505 result mismatch"
        print("3505 check passed")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")

