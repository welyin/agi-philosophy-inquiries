"""Check total-spin singlet conversion and recoil in the eight-site weak doublet."""
import argparse
import cmath
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIGMA = (
    np.array([[0,1],[1,0]], complex),
    np.array([[0,-1j],[1j,0]], complex),
    np.diag([1.,-1.])
)
I2 = np.eye(2)
SINGLET = np.array([0,1,-1,0], complex)/math.sqrt(2)
ODD = [(np.kron(s,I2)-np.kron(I2,s))/2 for s in SIGMA]


def hop(mask, to, origin):
    if not mask & (1<<origin):
        return None
    sign = (-1)**((mask & ((1<<origin)-1)).bit_count())
    reduced = mask ^ (1<<origin)
    if reduced & (1<<to):
        return None
    sign *= (-1)**((reduced & ((1<<to)-1)).bit_count())
    return reduced | (1<<to), sign


def add(target, key, vector):
    target[key] = target.get(key, np.zeros(4, complex)) + vector


def one_transition(L, closed, hole, target, site):
    result = {}
    wave = cmath.exp(2j*math.pi*(hole-target)*site/L)/L
    for a, b in itertools.product(range(2),repeat=2):
        out, sign = hop(closed,2*target+a,2*hole+b)
        for s, odd in zip(SIGMA, ODD):
            add(result, out, wave*sign*s[a,b]*(odd@SINGLET)/2)
    return result


def norm2(state):
    return sum(float(np.vdot(v,v).real) for v in state.values())


def certify_total_singlet(L, state):
    total_raise = {}
    raise_ref = np.array([[0.,1.],[0.,0.]])
    total_ref = np.kron(raise_ref,I2)+np.kron(I2,raise_ref)
    ref_mz = np.array([1,0,0,-1])
    for mask, rv in state.items():
        mz = sum(((mask>>(2*j))&1)-((mask>>(2*j+1))&1) for j in range(L))/2
        assert np.max(abs((mz+ref_mz)*rv)) < 1e-12
        add(total_raise,mask,total_ref@rv)
        for p in range(L):
            step = hop(mask,2*p,2*p+1)
            if step:
                add(total_raise,step[0],step[1]*rv)
    assert norm2(total_raise) < 1e-20


def solve():
    inp = json.loads((HERE.parent/"3167"/"inputs.json").read_bytes())
    case = inp["strain_case"]
    L,n = case["L"],case["n"]
    assert (L,n,inp["group_order"]) == (8,2,12)
    def shells(k,q):
        return [-2*math.cos(2*math.pi*(r-q*k/12)/L) for r in range(L)]

    sectors = []
    for k in range(12):
        color = 3*sum(sorted(shells(k,-2))[:n])
        weak = sorted(shells(k,3))
        sectors.append((color+2*sum(weak[:n]),color+sum(weak[:n+1])+sum(weak[:n-1])))
    e0 = min(x[0] for x in sectors)
    e1 = min(x[1] for x in sectors)
    local = shells(2,3)
    lo = [r for r,x in enumerate(local) if abs(x-min(local))<1e-10]
    second = min(x for x in local if x>min(local)+1e-10)
    hi = [r for r,x in enumerate(local) if abs(x-second)<1e-10]
    closed = sum(3<<(2*r) for r in lo)
    local_strengths = []
    recoil = {}
    for hole, target in itertools.product(lo,hi):
        ph = one_transition(L,closed,hole,target,0)
        certify_total_singlet(L,ph)
        local_strengths.append(norm2(ph))
        uniform = {}
        for site in range(L):
            for mask,rv in one_transition(L,closed,hole,target,site).items():
                add(uniform,mask,rv)
        assert norm2(uniform) < 1e-24
        q = (target-hole+L//2)%L-L//2
        recoil[str(q)] = round(.2*(1-math.cos(2*math.pi*q/L)),9)
    assert np.allclose(local_strengths, 1.5/L**2)
    return {
        "L": L, "n": n, "holonomy": 2, "weak_closed_shell_indices": lo,
        "weak_first_empty_orbital_indices": hi,
        "kinetic_S0_ground_sectors": [k for k,x in enumerate(sectors) if abs(x[0]-e0)<1e-10],
        "kinetic_S1_ground_sectors": [k for k,x in enumerate(sectors) if abs(x[1]-e1)<1e-10],
        "global_energy_crossing_2lambda_minus_Delta_over_J": round(e1-e0,10),
        "fixed_k2_energy_crossing_2lambda_minus_Delta_over_J": round(second-min(local),10),
        "lowest_ph_triplets": len(local_strengths),
        "single_labeled_ph_amplitude_over_g": round(math.sqrt(local_strengths[0]),10),
        "combined_bright_amplitude_over_g": round(math.sqrt(sum(local_strengths)),10),
        "first_order_dark_total_spin_zero_directions": len(local_strengths)-1,
        "uniform_spin_density_projected_amplitude": 0,
        "mobile_station_JR_over_J": .1, "recoil_cost_over_J_by_momentum_index_change": recoil
    }


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=solve()
    target=HERE/"independent_results.json"
    if args.check:
        assert result == json.loads(target.read_bytes())
        print("3169 independent OK: two thresholds, many-body singlet, bright/dark matrix elements and station recoil")
    else:
        target.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
