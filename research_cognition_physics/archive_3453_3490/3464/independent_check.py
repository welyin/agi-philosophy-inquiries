"""Closed pulse on two compensating, two-site molecules with a finite role lock."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
B = np.array([1., 1.])/np.sqrt(2)
D = np.array([-1., 1.])/np.sqrt(2)
TRAVEL = [np.eye(2)+np.outer(D, D), np.outer(B, B)]


def orbital(y, delta, t, species):
    w = np.array([-np.sqrt(y), 1.])/np.sqrt(1+y)
    return delta*np.outer(w, w)+y*t*TRAVEL[species]


def molecule(y, delta):
    # The positive and negative signed bonding modes are real, site delocalized states.
    blocks = [orbital(y, delta, t, s) for t in (-2., 2.) for s in (0, 1)]
    levels = np.sort(np.concatenate([np.linalg.eigvalsh(h) for h in blocks]))
    return [float(np.sum(levels[:n])) for n in (2,4,8)]


def calc():
    out = []
    for delta in (16., 64., 256.):
        gap_ground = np.linalg.eigvalsh(orbital(1.2, delta, -2., 0))
        time = 2*np.pi/(gap_ground[1]-gap_ground[0])
        cold = np.array(molecule(1., delta))
        static = (np.array(molecule(.8, delta))+np.array(molecule(1.2, delta)))/2-cold
        work_hold = 0.
        work_cycle = 0.
        modes = []
        for y in (.8,1.2):
            for s in (0, 1):
                h0 = orbital(1., delta, -2., s)
                h = orbital(y, delta, -2., s)
                levels, v = np.linalg.eigh(h)
                psi = v @ (np.exp(-1j*time*levels)*(v.T@B))
                p = float(abs(np.vdot(D,psi))**2)
                cost_first = float(B@(h-h0)@B)
                work_hold += cost_first
                work_cycle += float(np.vdot(psi, h0@psi).real-B@h0@B)
                gap0 = float(D@h0@D-B@h0@B)
                direct = float(np.vdot(psi,(h0-h)@psi).real)+cost_first
                assert abs(direct-gap0*p)<1e-11
                modes.append(dict(y=y, material=("A","B")[s], final_upper_probability=p,
                                  deposited_work=direct))
        assert modes[2]["final_upper_probability"]<1e-25 and modes[3]["final_upper_probability"]>1e-7
        assert abs(static[2])<1e-10 and static[0]<0 and work_cycle>0
        out.append(dict(lock=delta, pulse_time=float(time), initial_quench_work=work_hold,
                        closed_pulse_total_work=work_cycle,
                        average_static_energy_change_on_2_4_8_occupied_levels=static.tolist(),
                        individual_modes=modes))
    return out


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    if isinstance(a,(float,int)):
        return math.isclose(a,b,abs_tol=2e-9,rel_tol=2e-8)
    return a==b


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    checking=p.parse_args().check
    rows=calc()
    path=HERE/"independent_results.json"
    if checking:
        assert close(rows,json.loads(path.read_text(encoding="utf8")))
    else:
        path.write_text(json.dumps(rows,indent=2)+"\n",encoding="utf8")
    print("3464 independent OK")
