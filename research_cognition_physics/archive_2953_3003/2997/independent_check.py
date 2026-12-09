"""Three occupied fermion orbitals on a five-site graph with two different loop frames."""
import argparse
import itertools
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
A = np.diag([1j,-1j,1.])
TEMPERATURES = (.05,.5,2.)
TIMES = (3., 12., 36.)


def one_particle(theta, cut):
    c, s = np.cos(theta), np.sin(theta)
    v = np.array([[c,0,-s],[0,1,0],[s,0,c]])
    b = v @ A @ v.T
    h = np.zeros((15,15),complex)
    for x,y,w in [(0,1,np.eye(3)),(1,2,np.eye(3)),(2,0,A),
                  (0,3,np.eye(3)),(3,4,np.eye(3)),(4,0,b)]:
        if cut and (x,y) == (2,0):
            continue
        h[3*y:3*y+3,3*x:3*x+3] = -w
        h[3*x:3*x+3,3*y:3*y+3] = -w.conj().T
    assert np.max(abs(h-h.conj().T)) < 1e-15
    return h


def three_particle(h1, u, sector):
    basis = [q for q in itertools.combinations(range(15),3) if sum(i%3==1 for i in q)==sector]
    masks = [sum(1 << i for i in q) for q in basis]
    ids = {mask: j for j, mask in enumerate(masks)}
    h = np.zeros((len(basis),)*2,complex)
    for j,(q,mask) in enumerate(zip(basis,masks)):
        h[j,j] = u*sum(i//3!=k//3 for i,k in itertools.combinations(q,2))
        for occupied in q:
            after = mask ^ (1 << occupied)
            for target in np.flatnonzero(h1[:,occupied]):
                target = int(target)
                if after & (1 << target):
                    continue
                final = after | (1 << target)
                crossings = (mask & ((1 << occupied)-1)).bit_count() + (after & ((1 << target)-1)).bit_count()
                h[ids[final],j] += (-1)**crossings*h1[target,occupied]
    assert np.max(abs(h-h.conj().T)) < 1e-14
    return h, basis


def thermo(vals, temp):
    floor = min(vals)
    w = np.exp(-(vals-floor)/temp)
    f = floor-temp*np.log(sum(w))
    return float(f), float(np.dot(w,vals)/sum(w))


def solve(theta, u, cut=False):
    h1 = one_particle(theta, cut)
    levels = []
    dynamics = {}
    for n2 in range(4):
        h, basis = three_particle(h1,u,n2)
        en, vec = np.linalg.eigh(h)
        resid = np.linalg.norm(h @ vec-vec*en)
        ortho = np.linalg.norm(vec.conj().T @ vec-np.eye(len(en)))
        assert resid+2*np.max(abs(en))*ortho < 5e-11
        levels.extend(en)
        if n2!=1:
            continue
        start = basis.index((0,1,2))
        clumps = [j for j,q in enumerate(basis) if q[0]//3==q[-1]//3]
        for time in TIMES:
            state = vec @ (np.exp(-1j*time*en)*vec[start].conj())
            dynamics[str(time)] = [float(abs(state[start])**2),float(sum(abs(state[clumps])**2))]
        conditional = en
    levels = np.sort(levels)
    assert len(levels)==455 and len(conditional)==225
    one = np.linalg.eigvalsh(h1)
    if u==0:
        check = np.sort([sum(x) for x in itertools.combinations(one,3)])
        assert np.max(abs(check-levels)) < 2e-12
    return {"ground": float(levels[0]), "lowest_one_second_color": float(conditional[0]),
            "one_particle_ground": float(one[0]),
            "thermal": {str(t): thermo(levels,t) for t in TEMPERATURES},
            "fixed_one_second_color_thermal": {str(t): thermo(conditional,t) for t in TEMPERATURES},
            "clump_return_and_any_clump": dynamics}


def compute():
    rows = {}
    for u in (8.,12.):
        base = solve(0,u)
        for fraction in (.25,.5):
            row = solve(np.pi*fraction,u)
            work = {k: row["thermal"][k][0]-base["thermal"][k][0] for k in base["thermal"]}
            sector_work = {k: row["fixed_one_second_color_thermal"][k][0]-
                           base["fixed_one_second_color_thermal"][k][0] for k in base["thermal"]}
            rows[f"U{u:g}_angle_pi_{fraction:g}"] = {
                "base": base, "after": row, "one_particle_ground_change":
                row["one_particle_ground"]-base["one_particle_ground"],
                "ground_work": row["ground"]-base["ground"], "isothermal_three_carrier_work": work,
                "sector_one_second_color_work": sector_work}
    cut0,cut1 = solve(0,8.,True),solve(np.pi/2,8.,True)
    cutdiff = max(abs(cut0["thermal"][str(t)][0]-cut1["thermal"][str(t)][0]) for t in TEMPERATURES)
    assert cutdiff < 1e-12
    assert abs(cut0["clump_return_and_any_clump"]["36.0"][0]-cut1["clump_return_and_any_clump"]["36.0"][0]) < 1e-11
    solve(np.pi/4,0)
    rows["cut_A_keep_B_at_U8"] = {"thermal_work_roundoff_bounded_by": 1e-12,
        "return_probability_change_roundoff_bounded_by": 1e-11}
    return rows


def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            check(a[key],b[key])
    else:
        np.testing.assert_allclose(a,b,atol=1e-10,rtol=1e-9)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    f = parser.add_mutually_exclusive_group(required=True)
    f.add_argument("--write",action="store_true")
    f.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=compute()
    dst=HERE/"independent_results.json"
    if args.write:
        with dst.open("x",encoding="utf-8") as handle:
            json.dump(data,handle,allow_nan=False,indent=2)
            handle.write("\n")
    else:
        check(data,json.loads(dst.read_text(encoding="utf-8")))
        print("2997 independent: 455 three-carrier states, 225-state preparation, two loops and cut control passed")
