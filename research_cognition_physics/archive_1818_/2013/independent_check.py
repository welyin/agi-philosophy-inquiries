"""Sequential, locally covariant two-packet transport with independently chosen endpoint sectors."""

import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
D = 3
I = np.eye(D)


def close(a, b):
    np.testing.assert_allclose(a,b,rtol=0,atol=2e-12)


def tidy(x):
    return round(float(np.real(x)), 12) + 0.


def basis(sign):
    columns = []
    for a in range(D):
        if sign == 1:
            columns.append(np.kron(I[a],I[a]))
        for b in range(a+1,D):
            columns.append((np.kron(I[a],I[b])+sign*np.kron(I[b],I[a]))/np.sqrt(2))
    return np.column_stack(columns)


BASES = [basis(1),basis(-1)]
PROJ = [v @ v.T for v in BASES]


def second_receiver(v):
    # B_{ab,m} is the normalized real basis of the two-output irrep.
    size = v.shape[1]
    j = (np.sqrt(D/size)*v.reshape(D,D,size).transpose(1,2,0)).reshape(D*size,D)
    close(j.conj().T @ j, I)
    for h in (np.array([[0,1,.3j],[1,.2,.4],[-.3j,.4,-.2]]),
              np.array([[.7,-.3j,.2],[.3j,-.5,1j],[.2,-1j,-.2]])):
        eigen, states = np.linalg.eigh(h)
        u = (states*np.exp(1j*eigen)) @ states.conj().T
        rep = v.conj().T @ np.kron(u,u) @ v
        close(np.kron(u,rep.conj()) @ j, j @ u.conj())
    return j.reshape(D,size,D)


def verify_route(probs, bell):
    # probs[i,j] is conditional on the low exchange sector.
    operators = []
    for i,j in product(range(2),repeat=2):
        chance = probs[i,j]
        if not chance:
            continue
        left, right = BASES[i], BASES[j]
        receiving = second_receiver(right)
        # The index a was already sent out in packet 1. The second receiver
        # acts on its old conjugate partner and emits b, with no action on a.
        for low_vector in left.T:
            for mu in range(right.shape[1]):
                out = receiving[:,mu,:].T.reshape(9)/np.sqrt(D)
                operators.append(np.sqrt(chance)*np.outer(out,low_vector.conj()))
    close(sum(k.conj().T @ k for k in operators),np.eye(9))
    def chan(input_state):
        return sum(k @ input_state @ k.conj().T for k in operators)
    for a,b in product(range(9),repeat=2):
        unit = np.zeros((9,9),complex)
        unit[a,b]=1
        reduced = np.trace(chan(unit).reshape(D,D,D,D),axis1=1,axis2=3)
        close(reduced, I*np.trace(unit)/D)
    result = np.array([[sum(np.linalg.norm(pj @ k @ bell @ pi.T)**2 for k in operators)
                        for pj in PROJ] for pi in PROJ])
    close(result, np.diag([2/3,1/3]) @ probs)
    gram = np.array([[np.vdot(a,b) for b in operators] for a in operators])
    close(gram,np.diag(np.diag(gram)))
    assert np.min(np.diag(gram).real)>0
    labelled = result[0,1]+result[1,0]
    wrong_casimir = sum(result[i,j]*(a-b)**2 for i,a in enumerate((10/3,4/3))
                        for j,b in enumerate((10/3,4/3)))
    close(wrong_casimir,4*labelled)
    return {"output_plus_given_low_plus_minus":[tidy(x) for x in probs[:,0]],
            "full_chosen_source_joint":[[tidy(x) for x in row] for row in result],
            "minimum_final_pure_environment_dim":len(operators),
            "different_end_irreps":tidy(labelled),"field_Casimir_diff_square":tidy(wrong_casimir)}


def calculate():
    old = runpy.run_path(str(HERE.parent/"2009"/"independent_check.py"))
    pair = old["block"](old["prepared_leaf_pairs"](1)[0],1)
    bell = np.kron(pair,pair)/np.linalg.norm(pair)**2
    close(bell,bell[0,0]*np.eye(9))
    configs = {"matched":(1,0),"opposite":(0,1),"always_symmetric":(1,1),
               "always_antisymmetric":(0,0),"full_table":(.8,.3),
               "no_low_to_high_sector_message":(.4,.4)}
    rows = {}
    for name, plus in configs.items():
        rows[name] = verify_route(np.array([[p,1-p] for p in plus]),bell)
    r = json.loads((HERE.parent/"2007"/"results.json").read_bytes())["new_thermal_ladder_ratio"]
    meter = {}
    for n in (-2,0):
        valid = []
        for start in range(5):
            j, current = start, n
            for _ in range(2):
                j -= 1 + ((current+2)**2-current**2)//4
                current += 2
                if not 0<=j<=4:
                    break
            else:
                valid.append(start)
        availability = sum(r**j for j in valid)/sum(r**j for j in range(5))
        meter[str(n)] = {"initial_cells":valid,"two_time_availability":tidy(availability)}
    return {"same_first_output_I_over_three":True,"routes":rows,"original_abelian_ledger":meter}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(),indent=2)+"\n").encode("utf-8")
    path = HERE/"independent_results.json"
    if args.check:
        if path.read_bytes() != data:
            raise SystemExit("2013 independent comparison differs")
    else:
        path.write_bytes(data)
    print("2013 independent",hashlib.sha256(data).hexdigest()[:12])
