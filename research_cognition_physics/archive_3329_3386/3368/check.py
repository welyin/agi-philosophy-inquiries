"""One quantum relay, physical spin operators, and finite-energy readouts."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent


def ports(a,b,c,w):
    return {"g":2*a*b*w, "Omega":2*a*c*(1-w),
            "d_in":2*a*c*w, "d_out":2*a*b*(1-w)}


def band(p,k,shift=1):
    t = np.array([[p["g"],-p["d_out"]*np.exp(-1j*k*shift)],[-p["d_in"],p["Omega"]]])
    return 2*np.linalg.svd(t,compute_uv=False)[::-1]


def verify_rank(p):
    zero = band(p,0)
    gap_product = p["g"]*p["Omega"]
    assert abs(gap_product-p["d_in"]*p["d_out"]) < 1e-13
    velocity = 4*gap_product/zero[1]
    assert abs(band(p,1e-5)[0]/1e-5 - velocity) < 1e-10
    return float(velocity)


def spin_actions(cells):
    size = 4**cells
    labels = np.arange(size)
    flips, bonds = [], []
    for k in range(2*cells):
        flips.append(np.eye(size)[labels ^ (1<<k)])
        neighbor = (k+1)%(2*cells)
        bit_difference = ((labels>>k) ^ (labels>>neighbor)) & 1
        bonds.append(np.diag(1.0-2*bit_difference))
    return flips,bonds


def relay_matrix(cells,delta,a,b,c,w):
    x,z = spin_actions(cells)
    ds = 4**cells
    ident = np.eye(ds)
    configurations = list(itertools.product(range(3),repeat=cells))
    total = len(configurations)*ds
    matrix = np.zeros((total,total))
    low = np.zeros((ds,ds))
    excited = np.zeros(total)
    for j in range(cells):
        m,s = 2*j,2*j+1
        endpoints = (math.sqrt(w)*(a*ident+b*x[m]+c*z[m]),
                     math.sqrt(1-w)*(a*ident+b*z[s]+c*x[s]))
        low -= sum(t.T@t for t in endpoints)
        for i,conf in enumerate(configurations):
            block = slice(i*ds,(i+1)*ds)
            if conf[j]:
                excited[block] += 1
                continue
            for side,t in enumerate(endpoints,1):
                target = configurations.index(conf[:j]+(side,)+conf[j+1:])
                other = slice(target*ds,(target+1)*ds)
                matrix[other,block] += math.sqrt(delta)*t
                matrix[block,other] += math.sqrt(delta)*t.T
    matrix[np.diag_indices(total)] += delta*excited
    p = ports(a,b,c,w)
    spin_model = -cells*(a*a+b*b+c*c)*ident
    for j in range(cells):
        m,s=2*j,2*j+1
        spin_model -= p["g"]*x[m]+p["Omega"]*x[s]+p["d_in"]*z[m]+p["d_out"]*z[s]
    assert np.max(np.abs(spin_model-low)) < 1e-13
    return matrix,low,excited


def finite(cells,delta,a,b,c,w):
    full,low,n = relay_matrix(cells,delta,a,b,c,w)
    f,states = np.linalg.eigh(full)
    target = np.linalg.eigvalsh(low)
    error = float(np.max(np.abs(f[:len(target)]-target)))
    s = abs(a)+abs(b)+abs(c)
    q_gap = delta-math.sqrt(delta)*cells*s
    low_size = cells*s*s
    bound = None
    if q_gap > 0:
        v = math.sqrt(delta)*cells*s
        bound = low_size*(low_size/delta + (v+low_size)**2/(delta*q_gap))
        assert error <= bound+1e-10
    occupation = float(np.dot(states[:,0]**2,n)/cells)
    return {"dimension":len(f), "ground":f[0], "first_gap":f[1]-f[0],
            "ideal_first_gap":target[1]-target[0], "max_error_low_band":error,
            "bound_low_band":bound, "occupied_relays_per_cell_in_ground":occupation}


def explicit_arms(a,b,c,w,params):
    # One physical cell, open at the right: the neighboring material stays explicit.
    ds = 8
    basis = np.arange(ds)
    x0 = np.eye(ds)[basis ^ 1]
    x1 = np.eye(ds)[basis ^ 2]
    z01 = np.diag(1-2*((basis ^ (basis>>1)) & 1))
    z12 = np.diag(1-2*(((basis>>1) ^ (basis>>2)) & 1))
    ident = np.eye(ds)
    gates = [[ident,ident],[x0,z12],[z01,x1]]
    delta,lam,t = (params[k] for k in ("relay_gap","arm_detuning","outgoing_coupling"))
    incoming = math.sqrt(delta)*np.array([a,b,c])/t
    v = np.zeros((6*ds,3*ds))
    expect = np.zeros((3*ds,3*ds))
    def block(i):
        return slice(i*ds,(i+1)*ds)
    for r,amp in enumerate(incoming):
        for side,weight in enumerate([w,1-w]):
            slot=block(2*r+side)
            v[slot,block(0)] = math.sqrt(lam*weight)*amp*ident
            v[slot,block(side+1)] = math.sqrt(lam)*t*gates[r][side]
            cross = -math.sqrt(weight)*amp*t*gates[r][side]
            expect[block(0),block(side+1)] += cross
            expect[block(side+1),block(0)] += cross.T
    expect[block(0),block(0)]=-sum(incoming**2)*ident
    for i in [1,2]:
        expect[block(i),block(i)]=-3*t*t*ident
    def schur_energy(e):
        return v.T@np.linalg.solve((e-lam)*np.eye(6*ds),v)
    assert np.max(np.abs(schur_energy(0)-expect)) < 1e-12
    e = params["probe_energy"]
    relative = np.linalg.norm(schur_energy(e)-expect)/np.linalg.norm(expect)
    assert abs(relative-abs(e/(lam-e))) < 1e-12
    return {"arm_states":6,"terminal_states_including_park":3,
            "park_scalar_shift":-sum(incoming**2),"each_terminal_scalar_shift":-3*t*t,
            "relative_schur_change_at_probe_energy":relative}


def calc(d):
    a,b,c = (d["arms_sqrt_energy"][k] for k in ("straight","first","second"))
    w = d["material_exit_probability"]
    p = ports(a,b,c,w)
    velocity = verify_rank(p)
    cases=[]
    for change in d["changes"]:
        other = ports(a,change["first"],change["second"],change["weight"])
        cases.append({"couplings":other,"velocity":verify_rank(other),
                      "energies_at_0.3":band(other,0.3).tolist()})
    recorded = dict(p)
    recorded["Omega"] *= d["source_second_arm_overlap"]
    flips,bonds = spin_actions(1)
    isolated_spectrum = np.linalg.eigvalsh(-p["g"]*flips[0]-p["Omega"]*flips[1]
                          -(p["d_in"]+p["d_out"])*bonds[0])
    gaps = [finite(d["physical_cells"],delta,a,b,c,w) for delta in d["relay_gaps"]]
    assert all(x["max_error_low_band"]>y["max_error_low_band"] for x,y in zip(gaps,gaps[1:]))
    return {"ports":p, "velocity":velocity, "branches":[band(p,k).tolist() for k in d["wavevectors"]],
            "changed_physical_arms":cases,"two_cells":gaps,
            "recorded_source_arm_gap":band(recorded,0)[0],
            "abstract_unshifted_bilinear_lower_energy_at_pi":band(p,math.pi,shift=0)[0],
            "physical_uncrossed_spin_cell_first_gap":isolated_spectrum[1]-isolated_spectrum[0],
            "explicit_arm_graph":explicit_arms(a,b,c,w,d["physical_arm_calibration"])}


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):
        return [clean(v) for v in x]
    if isinstance(x,(float,np.floating)):
        return round(float(x),10) or 0.0
    return x


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=clean(calc(json.loads((BASE/"inputs.json").read_text(encoding="utf-8"))))
    path=BASE/"results.json"
    if args.check:
        if result != json.loads(path.read_text(encoding="utf-8")):
            raise SystemExit("3368 results differ")
        print("3368 OK")
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
