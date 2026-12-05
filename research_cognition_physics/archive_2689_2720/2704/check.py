"""Track a single moving gate Choi pair through a real path record and terminal routing."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
I = np.eye(2, dtype=complex)
X = I[::-1]
Y = np.array([[0,-1j],[1j,0]])
Z = np.diag([1,-1])
PAULIS = [X, Y, Z]
PHI = np.array([1,0,0,1]) / np.sqrt(2)
MINUS = np.array([[0,1],[-1,0]]) / np.sqrt(2)
BASIS = np.column_stack([np.kron(I, v) @ PHI for v in [I, 1j*X, 1j*Y, 1j*Z]])
BELLS = [((np.kron(I,k) @ PHI).reshape(2,2)) for k in [I, X, Z, X@Z]]


def rotor(axis, angle):
    axis = np.asarray(axis) / np.linalg.norm(axis)
    return np.r_[np.cos(angle), np.sin(angle) * axis]


def unit(q):
    return q[0]*I + 1j*sum(x*p for x,p in zip(q[1:], PAULIS))


def encounter(seed, station, enabled=True):
    """A true click copies occupied path to the resident flag before dispatch forward."""
    v = BASIS @ seed
    a = BASIS @ station
    proj = np.outer(a, a.conj())

    def splitter(prob):
        c, s = np.sqrt(1-prob), np.sqrt(prob)
        return np.array([[c,-s],[s,c]])

    sorter = np.kron(splitter(CFG["first_station_click_on_alignment"]), proj)
    sorter += np.kron(splitter(CFG["first_station_click_on_orthogonal"]), np.eye(4)-proj)
    sent = (sorter @ np.r_[v,np.zeros(4)]).reshape(2,4)
    lines = np.zeros((2,2,4), complex)  # travelling rail, resident receipt, Choi pair
    for rail in range(2):
        flag = rail if enabled else 0
        lines[rail ^ flag,flag] += sent[rail]
    return lines


def terminal(program, at_d):
    """All 16 physical double Bell flags, then opposite measured exits in the neutral pair."""
    prog = program.reshape(2,2)
    dest = (BASIS @ at_d).reshape(2,2)
    flags, hit = [], 0.
    for i, ba in enumerate(BELLS):
        for j, bb in enumerate(BELLS):
            addr = np.einsum("xy,xp,yq,pe,qf->ef", MINUS, ba.conj(), bb.conj(), prog, dest)
            flags.append(float(np.vdot(addr, addr).real))
            if i == j == 0:
                for pauli in PAULIS:
                    _, vec = np.linalg.eigh(pauli)
                    exits = vec.conj().T @ addr @ vec.conj()
                    hit += (abs(exits[0,1])**2 + abs(exits[1,0])**2)/3
    return float(hit), np.asarray(flags)


def run_case(n, a, d, move, cargo):
    o = np.real_if_close(BASIS.conj().T @ np.kron(I,move) @ BASIS).real
    assert np.linalg.norm(o.T @ o - np.eye(4)) < 1e-12
    path = encounter(n, a)
    errors = [np.linalg.norm(path[1]), np.linalg.norm(encounter(n,a,False)[:,1])]
    out, weight, avg = [], 0., 0.
    for r in CFG["first_station_ticks"]:
        # Neither a second original program nor a preparation controlled by n is used.
        actual = np.kron(I, move) @ path[0,r]
        hit, flags = terminal(actual, d)
        p = np.vdot(actual, actual).real
        alpha, along = (np.sqrt(0.2),np.sqrt(0.8)) if r else (np.sqrt(0.8),np.sqrt(0.2))
        beta = along-alpha
        c = d @ o @ (alpha*n + beta*(a@n)*a)
        p_calc = alpha**2+(along**2-alpha**2)*(a@n)**2
        pred = p_calc/48 + c**2/24
        q = BASIS.conj().T @ actual
        errors += [abs(hit-pred), abs(p-p_calc), np.max(abs(flags - p/16)),
                   np.linalg.norm(q.imag), np.linalg.norm(unit(q.real).conj().T@unit(q.real)-p*I)]
        # Same unknown payload, entangled with a private old partner, follows its occupied rail.
        full = (path[0,r,:,None]*cargo.reshape(1,-1)).reshape(4,-1)
        expected = p*np.outer(cargo.ravel(), cargo.ravel().conj())
        errors.append(np.linalg.norm(full.T @ full.conj()-expected))
        weight += p
        avg += abs(a @ (BASIS.conj().T @ path[0,r]))**2
        out.append({"first_flag":r, "first_probability":round(float(p),10),
                    "two_receipt_joint_probability":round(hit,10)})
    errors += [abs(weight-1), abs(avg-(a@n)**2)]
    return out, max(errors)


def verify():
    rng = np.random.default_rng(CFG["seed"])
    cargo = rng.normal(size=(2,5)) + 1j*rng.normal(size=(2,5))
    cargo /= np.linalg.norm(cargo)
    a = rotor([0,0,1],0.09)
    d = rotor([1,1,0],0.18)
    small, residuals = [], []
    for angle, shift in CFG["holdout_acute_parameters"]:
        n = rotor([2,1,3],angle)
        case, err = run_case(n, a, d, unit(rotor([1,-2,1],shift)), cargo)
        small.append(case)
        residuals.append(err)
    broad = []
    c = CFG["boundary_gram_abs"]
    # The same two physical stations serve both candidate travellers.
    a = np.array([1.,0.,0.,0.])
    transverse = np.sqrt(1-c*c)
    d = np.array([c,transverse,0.,0.])
    for sign in (1,-1):
        component = (sign*c-c*c)/transverse
        n = np.array([c,component,np.sqrt(1-c*c-component*component),0.])
        assert abs(d@n-sign*c)<1e-14
        case, err = run_case(n,a,d,I,cargo)
        broad.append(case[1]["two_receipt_joint_probability"])
        residuals.append(err)
    assert abs((broad[0]-broad[1])-1/810) < 2e-10
    assert max(residuals)<1e-12
    return {"round":2704, "repeat_original_unknown_program":False, "mobile_payload_partner_dimension":5,
            "acute_windows":small, "same_three_pair_tables_first_and_last_click":broad,
            "predicted_gap": "1/810", "largest_residual_12dp":round(float(max(residuals)),12)}


if __name__=="__main__":
    data = (json.dumps(verify(), indent=2)+"\n").encode()
    path = HERE/"results.json"
    if "--check" in sys.argv or path.exists():
        assert path.read_bytes()==data
    else:
        with path.open("xb") as stream:
            stream.write(data)
    print("2704 verified",hashlib.sha256(data).hexdigest()[:12])
