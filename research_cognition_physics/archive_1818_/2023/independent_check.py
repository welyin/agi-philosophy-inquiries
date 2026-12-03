"""Check fixed local energy and two complementary charge-neutral work tests."""
import argparse
from fractions import Fraction
import hashlib
import itertools
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=3e-12)


def project(v):
    return np.outer(v,v.conj())


def num(x):
    return round(float(np.real(x)),12)+0.


def source():
    old = runpy.run_path(str(HERE.parent/"2017"/"check.py"))
    q, _, _, _ = old["sources"]()
    p = {s: np.trace(op).real/9 for s,op in old["P"].items()}
    output = [old["meter"](s,True) for s in ("plus","minus")]
    old["verify_cells"]()
    close(output,[(2,0),(0,2)])
    close(np.sum(output,axis=0),[2,2])
    tree = runpy.run_path(str(HERE.parent/"2009"/"independent_check.py"))
    for sign in (0,1):
        raw,_,_ = tree["prepared_leaf_pairs"](sign)
        block = tree["block"](raw,1)[:2,:2]
        close(block/block[0,0],np.eye(2))
        close(np.linalg.norm(block)**2,1/4)
    ready = q**4 * 2 * p["plus"]*p["minus"]
    close(ready,9/1024)
    return {"two_opposite_actual_calls_per_four_ready_trees":str(Fraction(ready).limit_denominator()),
            "one_extra_tree_for_entangled_two_addresses":"1/4",
            "accepted_per_five_ready_trees":str(Fraction(ready/4).limit_denominator())}


def standards():
    basis = np.eye(3)
    logical = basis[:,[0,2]]
    # A physical pair of independent equal-gap ladders, restricted to total 2.
    lowering = np.diag(np.sqrt([1.,2.]),1)
    full = np.kron(lowering,lowering.T)+np.kron(lowering.T,lowering)
    H = np.diag(np.add.outer(np.arange(3.),np.arange(3.)).ravel())
    close(H@full,full@H)
    shell = [6,4,2]
    h = full[np.ix_(shell,shell)]
    vals, vecs = np.linalg.eigh(h)
    def pulse(angle):
        return (vecs*np.exp(-1j*angle*vals))@vecs.conj().T
    def read(angle,phase):
        op = pulse(angle) @ np.diag(np.exp(1j*phase*np.array([2,1,0])/2))
        return op.conj().T @ (2*project(basis[:,1])-np.eye(3)) @ op
    z = np.diag([1.,-1.,-1.])
    x = read(np.pi/4,0)
    y = read(np.pi/4,np.pi/2)
    for op in (x,y,z):
        close(op@op,np.eye(3))
        close((op@basis[:,1])[0::2],np.zeros(2))
    X,Y,Z = [logical.T@m@logical for m in (x,y,z)]
    close(X,np.array([[0,1],[1,0]]))
    close(-np.kron(Y,Y),np.kron(X,X)@np.kron(Z,Z))
    for offset in (-.01,.01):
        dirty = read(np.pi/4+offset,0)-x
        close(np.linalg.norm(dirty,2),2*abs(np.sin(2*offset)))
        close(np.linalg.norm(logical.T@dirty@logical,2),2*np.sin(2*offset)**2)
    return {"X":x,"Y":y,"Z":z},logical


def calculate():
    costs = source()
    ops,code = standards()
    zero,one = code.T
    a,b = np.kron(zero,zero),np.kron(one,one)
    bell = (a+b)/np.sqrt(2)
    # Actual extra address qubits control swaps independently, then are read in X.
    for s,t in itertools.product((-1,1),repeat=2):
        state = (a+s*t*b)/np.sqrt(8)
        close(np.linalg.norm(state)**2,1/4)
        correction = np.kron(np.eye(3) if s*t==1 else np.diag([-1.,1.,1.]),np.eye(3))
        close(project(2*correction@state),project(bell))
    opposite = (a-b)/np.sqrt(2)
    models = {"coherent":project(bell),"dephased":(project(a)+project(b))/2,
              "one_eighth_signed_stay":(7*project(bell)+project(opposite))/8}
    baseline = models["coherent"]
    result = {}
    for label,rho in models.items():
        close(np.diag(rho),np.diag(baseline))
        close(np.trace(rho.reshape(3,3,3,3),axis1=0,axis2=2),code@code.T/2)
        corr = {k:num(np.trace(rho @ np.kron(o,o))) for k,o in ops.items()}
        close(corr["Z"],1)
        close(corr["Y"],-corr["X"])
        result[label] = {"pair_correlation":corr,
                         "joint_both_middle_on_X":num(np.trace(rho@np.kron((np.eye(3)+ops["X"])/2,
                                                                           (np.eye(3)+ops["X"])/2))),
                         "overlap_with_original_logical_bell":num(bell@rho@bell)}
    leakage=.01
    cx,cz=.78,.98
    low=max(-1.,cx+cz-1-2*leakage)
    high=min(1.,1-max(0.,abs(cx-cz)-2*leakage))
    return {"source":costs,"two_gaps_each_layer_for_all_three_models":2,"samples":result,
            "sensitivities_for_0p01_radian_pulse_per_station":{
                "two_station_correlation_allowance_unrestricted_fixed_energy_code":num(4*np.sin(.02)),
                "two_station_allowance_within_two_extremal_words":num(4*np.sin(.02)**2)},
            "example_established_true_XX_ZZ_leakage":[cx,cz,leakage],
            "held_out_minus_YY_interval_for_example":[num(low),num(high)]}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=(json.dumps(calculate(),indent=2,ensure_ascii=False)+"\n").encode()
    path=HERE/"independent_results.json"
    if args.check:
        if json.loads(path.read_bytes())!=json.loads(data):
            raise ValueError("Physical three-level response changed")
    else:
        path.write_bytes(data)
    print("2023 independent",hashlib.sha256(data).hexdigest()[:12])
