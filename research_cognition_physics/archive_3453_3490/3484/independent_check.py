"""Independent energy bound and a small direct matrix-exponential test for a writing cursor."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def evolution(h, t):
    e, v = np.linalg.eigh(h)
    return (v * np.exp(-1j * t * e)) @ v.conj().T


def solve():
    cfg = json.loads((HERE / "inputs.json").read_bytes())
    parent = json.loads((HERE / cfg["physical_color"]).read_bytes())
    main = json.loads((HERE / "results.json").read_bytes())
    electric = parent["electric_energy_per_casimir"] * np.diag([0, 3])
    swap = parent["exchange_energy"] * np.array([[1, np.sqrt(8)], [np.sqrt(8), -1]]) / 3
    total = electric + swap
    m = cfg["slow"]
    high = cfg["fast"]
    normsum = (high-m)*(np.linalg.norm(electric, 2)+np.linalg.norm(swap, 2))
    # Uniform Weyl upper bound for the spread of this particular Hamiltonian.
    locals_ = [a*electric+b*swap for a in (m,high) for b in (m,high)]
    emax = max(np.linalg.eigvalsh(h)[-1] for h in locals_)
    emin = min(np.linalg.eigvalsh(h)[0] for h in locals_)
    def target(first, second):
        hmid = high*first + m*second
        return evolution(high*total, 1) @ evolution(hmid, 2) @ evolution(m*total, 1)
    rows = []
    for case in main["cases"]:
        if "finite" not in case:
            continue
        width = case["bandwidth"] + emax - emin
        for record, (first, second) in zip(case["finite"], ((electric,swap),(swap,electric))):
            u = target(first, second)
            diff = high*u.conj().T@total@u - m*total
            tail_err = normsum*record["free_wrong_side"]
            # When free propagation is the ideal cursor its mean dressed kinetic energy is unchanged.
            fixed = (np.linalg.norm(diff,2)-tail_err)/width
            common = (np.ptp(np.linalg.eigvalsh(diff))/2-tail_err)/width
            any_u = ((high-m)*np.ptp(np.linalg.eigvalsh(total))/2-tail_err)/width
            assert 0 < any_u <= common < fixed < record["worst_isometry_error"]
            rows.append(dict(g=case["hop"], order=record["order"], bounded_energy_width=width,
                             free_cursor_error_floor=fixed, any_final_cursor_near_right_floor=common,
                             any_matter_unitary_near_right_floor=any_u))
    # New small box and sharply changed packet; no propagation code imported from the primary.
    x = np.arange(-32,33)
    g = 3.
    kinetic = g*(2*np.eye(len(x))-np.eye(len(x),k=1)-np.eye(len(x),k=-1))
    left = np.zeros(len(x), complex)
    left[abs(x)<=3] = np.array([1,4,7,9,7,4,1]) * 1j**np.arange(-3,4)
    left /= np.linalg.norm(left)
    final_free = evolution(kinetic,4) @ left
    el = m+(high-m)*(x>=6)
    sw = m+(high-m)*(x>=18)
    mat = np.kron(kinetic,np.eye(2))+np.kron(np.diag(el),electric)+np.kron(np.diag(sw),swap)
    v = evolution(mat,4) @ np.kron(left[:,None],np.eye(2))
    ideal = target(electric,swap)
    w = np.kron(final_free[:,None],ideal)
    width = np.ptp(np.linalg.eigvalsh(mat))
    A = w.conj().T@mat@w-v.conj().T@mat@v
    work = float(np.vdot(final_free,kinetic@final_free).real - np.vdot(left,kinetic@left).real)
    avg = np.vdot(final_free,el*final_free).real*electric+np.vdot(final_free,sw*final_free).real*swap
    assert np.linalg.norm(A-(work*np.eye(2)+ideal.conj().T@avg@ideal-m*total))<1e-12
    lower = np.linalg.norm(A,2)/width
    actual = np.linalg.norm(v-w,2)
    assert 0 < lower <= actual
    return dict(rows=rows, small_box=dict(g=g, width=width, isometry_error=actual, energy_lower=lower,
                                         energy_witness=np.linalg.eigvalsh(A).tolist()))


def match(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(match(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(match(x,y) for x,y in zip(a,b))
    if isinstance(a,str):
        return a==b
    return np.isclose(a,b,rtol=2e-8,atol=1e-10)


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    vals=solve()
    path=HERE/"independent_results.json"
    if ap.parse_args().check:
        assert match(vals,json.loads(path.read_bytes()))
    else:
        with path.open("x",encoding="utf8") as out:
            out.write(json.dumps(vals,indent=2)+"\n")
    print("independent conserved-energy lower bound verified")
