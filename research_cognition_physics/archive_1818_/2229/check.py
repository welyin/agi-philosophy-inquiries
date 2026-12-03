"""Spin-exchange implementation and cross-generation tests on the original paid tree."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import acos, pi, sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE/"inputs.json").read_bytes())
SPEC = spec_from_file_location("paid_tree",HERE / DATA["mechanical_transaction_module"])
TREE = module_from_spec(SPEC)
SPEC.loader.exec_module(TREE)
I = np.eye(2,dtype=complex)


def tensor_ops(ops):
    result = np.array([[1]])
    for op in ops:
        result = np.kron(result,op)
    return result


def material():
    p,m = np.eye(2)
    singlet = (np.kron(p,m)-np.kron(m,p))/sqrt(2)
    plus,zero,minus = np.kron(p,p),(np.kron(p,m)+np.kron(m,p))/sqrt(2),np.kron(m,m)
    code = np.column_stack((np.kron(singlet,singlet),
                            (np.kron(plus,minus)-np.kron(zero,zero)+np.kron(minus,plus))/sqrt(3)))
    project = code @ code.T
    assert np.allclose(code.T @ code,I)
    swaps = [np.swapaxes(np.eye(16).reshape(2,2,2,2,16),s,s+1).reshape(16,16) for s in (0,1)]
    for pauli in (np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]]),np.diag([1,-1])):
        total_spin = sum(tensor_ops([pauli if i==s else I for i in range(4)]) for s in range(4))/2
        assert np.allclose(total_spin @ code,0)
        for swap in swaps:
            assert np.allclose(total_spin@swap,swap@total_spin)
            assert np.allclose(project@swap,swap@project)
    small = [code.T@swap@code for swap in swaps]
    assert np.allclose(np.trace(small[0]@small[1])/2,-.5)
    return code,swaps


def evolution(generator,duration):
    spec,basis = np.linalg.eigh(generator)
    return (basis*np.exp(-1j*spec*duration)) @ basis.conj().T


def devices():
    code,(p,q) = material()
    prod_sin = sqrt(2/3)
    prod_cos = (1-prod_sin)/2
    alpha = (acos(prod_cos-prod_sin)+acos(prod_cos+prod_sin))/2
    beta = (acos(prod_cos-prod_sin)-acos(prod_cos+prod_sin))/2
    diagonal = (p+(2*q+p)/sqrt(3))/sqrt(2)
    setups = {"persistent":[evolution(p,alpha),evolution(q,beta)],
              "healing":[evolution(p,pi/2),evolution(diagonal,pi/2)]}
    small = {}
    for name,gates in setups.items():
        small[name]=[code.T @ gate @ code for gate in gates]
        for gate,little in zip(gates,small[name]):
            assert np.allclose(gate@code,code@little)
            assert np.allclose(np.linalg.det(little),1)
    return small


def signals(u,v):
    w = np.trace(v.conj().T @ u)/2
    assert abs(w.imag)<1e-12
    return float(abs(np.trace(u)/2)**2), float(w.real)


def next_pair(t,w):
    return (2*t-w)**2,1-2*(1-w)*(1+w-2*t)


def forecast_pair(w,v):
    if abs(1-w)<1e-13:
        return 1.
    next_t = (1-(1-v)/(2*(1-w)))**2
    return next_pair(next_t,v)[1]


def scan(gates):
    observed=[]
    for depth in range(1,7):
        histories=[]
        for root in (0,1):
            u = I.copy()
            for s in TREE.word(depth,root):
                u=gates[s]@u
            histories.append(u)
        t,w = signals(*histories)
        if observed:
            previous_w = observed[-1][1]
            assert 2*previous_w**2-1-3e-10 <= w <= 1+3e-10
            assert np.allclose([t,w],next_pair(*observed[-1]),atol=3e-10,rtol=0)
        if len(observed)>=2:
            assert abs(w-forecast_pair(observed[-2][1],observed[-1][1]))<4e-9
        observed.append((t,w))
    return observed


def finite_precision(e):
    # A natural interval enclosure for the two shots w,v in [-e,e].
    lo,hi = 1-e,1+e
    a_lo,a_hi = 1-hi/(2*lo),1-lo/(2*hi)
    bracket_lo,bracket_hi = lo-2*a_hi*a_hi,hi-2*a_lo*a_lo
    assert min(a_lo,bracket_lo)>0
    return [round(1-2*hi*bracket_hi,7),round(1-2*lo*bracket_lo,7)]


def pure_material_readouts():
    code, _ = material()
    singlet = code.conj().T @ np.eye(16)[:, int("0110", 2)]
    singlet /= np.linalg.norm(singlet)
    data = {}
    for name, (a, b) in devices().items():
        u, v = b @ a, a @ b
        relative = v.conj().T @ u
        fringe = complex(np.vdot(singlet, relative @ singlet))
        _, w = signals(u, v)
        assert np.allclose((relative + relative.conj().T)/2, w*I)
        assert np.isclose(fringe.real, w)
        # A different pure state, in an eigenline of the same relative operation.
        _, axes = np.linalg.eig(relative)
        eigenstate = axes[:, 0]
        assert np.isclose(abs(np.vdot(eigenstate, relative @ eigenstate)), 1)
        data[name] = {"eight_leaf_pure_material_fringe_re_im":
                      [round(fringe.real, 8), round(fringe.imag, 8)],
                      "fixed_phase_bell": round((1+fringe.real)/2, 8),
                      "phase_optimized_bell": round((1+abs(fringe))/2, 8)}
    return data


def run():
    cases = {name:scan(gates) for name,gates in devices().items()}
    assert np.allclose(cases["persistent"],[[.25,0]]*6)
    assert np.allclose([row[1] for row in cases["healing"]],[0,1,1,1,1,1])
    rng=np.random.default_rng(2229)
    for _ in range(30):
        gates=[]
        for _ in range(2):
            a,b,c,angle=rng.normal(size=4)
            axis=np.array([[c,a-1j*b],[a+1j*b,-c]])/np.linalg.norm([a,b,c])
            gates.append(evolution(axis,angle))
        scan(gates)
    # Use the actual recoil accounting. A synchronous first generation with one real
    # loan has equal flags; the second generation needs no loan on the registered source.
    rates = [TREE.full_source(1,1,0)["both_routes_eligible"],TREE.full_source(2,0,0)["both_routes_eligible"]]
    ledger={}
    for name,series in cases.items():
        ledger[name] = [round(paid*(1+abs(series[i][1]))/2,10) for i,paid in enumerate(rates)]
    # Expanded eight-trade test: same mechanics, real additional matter and headroom.
    start_j,start_n,start_r = DATA["additional_inventory_trial"]
    counts=[]
    for root in (0,1):
        debit,peak,up,income,final_j,_ = TREE.history(TREE.word(3,root),start_j,2)
        assert peak<=start_n and start_n+up<=DATA["work_levels_when_testing_eight_trades"]
        assert start_r+income<=DATA["receiver_levels_when_testing_eight_trades"]
        counts.append([start_n-debit,start_r+income,final_j])
    assert counts[0]==counts[1] and counts[0][1]>TREE.THERMAL["radiation_top"]
    return {"predicted_and_direct_first_six_generations_t_w":
                {name:[[round(abs(t),8),round(w,8)] for t,w in vals] for name,vals in cases.items()},
            "two_shallow_plus_minus_0p01_third_fringe_box":finite_precision(DATA["shallow_fringe_half_width"]),
            "full_source_paid_and_Bell_depths_1_2":ledger,
            "registered_paid_fractions_depths_1_2":rates,
            "larger_eight_trade_common_end_work_radiation_j":counts[0],
            "first_generation_with_pure_material":pure_material_readouts()}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    data=run()
    if args.check:
        assert data == json.loads((HERE/"results.json").read_bytes())
        print("2229 verified conserved four-spin implementation, recursive interference and paid full-source predictions.")
    else:
        print(json.dumps(data,indent=2))
