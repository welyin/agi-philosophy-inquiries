"""Test use of the measured electromagnetic sheet as the *same* family curve."""
import argparse
from fractions import Fraction
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf8"))


def indices(n, k):
    charges = {"u":(3,Fraction(2,3)), "d":(3,Fraction(-1,3)),
               "e":(1,Fraction(-1)), "nu":(1,Fraction(0))}
    out = {}
    for label,(rank,charge) in charges.items():
        value = rank*(k+charge*n)
        assert value.denominator == 1
        out[label] = int(value)
    return out


def calculate():
    cfg = read("inputs.json")
    fluxes = read(cfg["flux_receipts"])["orders_to_allowed_flux_at_receipts"]
    classes = [(int(d),n) for d,x in fluxes.items() for n in x]
    assert classes == [(6,1)]
    order,n = classes[0]
    area = read(cfg["sheet"])["uniform_witness_unit_area"]
    ranks = read(cfg["family_source"])["ranks_flux_1_through_6"]
    modeled_degrees = [m for m in range(1,7) if int(ranks[str(m)]) == m*(m+1)//2 == 2*m]
    assert modeled_degrees == [3]
    color = 3
    w = np.exp(2j*math.pi/color)
    P = np.diag(w**np.arange(color))
    Q = np.roll(np.eye(color),1,axis=0)
    np.testing.assert_allclose(P@Q@P.conj().T@Q.conj().T,w*np.eye(color),atol=2e-15)
    length = math.sqrt(area)
    low_mass_sq = (math.tau/(color*length))**2
    cuts = cfg["spectral_cuts_in_lowest_twisted_squared_units"]
    delta = cfg["spectral_resolution_same_units"]
    # In these units the two squared momenta are sums of integer squares.
    limit = math.ceil((math.sqrt(max(cuts)+delta)+2)/3)
    twisted = []
    base = []
    for r in range(color):
        for s in range(color):
            if r==s==0:
                continue
            T = np.linalg.matrix_power(P,r) @ np.linalg.matrix_power(Q,s)
            assert abs(np.trace(T)) < 1e-15
            np.testing.assert_allclose(P@T@P.conj().T,w**s*T,atol=2e-15)
            np.testing.assert_allclose(Q@T@Q.conj().T,w**(-r)*T,atol=2e-15)
            for i in range(-limit,limit+1):
                for j in range(-limit,limit+1):
                    twisted.append((3*i+s)**2+(3*j-r)**2)
                    base.append(9*(i*i+j*j))
    counts = lambda spectrum: [sum(y<cut for y in spectrum) for cut in cuts]
    assert all(abs(cut-y)>delta for cut in cuts for y in twisted+base)
    assert counts(twisted)==[0,4] and counts(base)==[8,8]
    # Direct linear equations on complex 3x3 matrices; subtract common scalar.
    basis = np.eye(9).reshape(9,3,3)
    commutators = np.column_stack([
        np.concatenate(((P@t-t@P).ravel(),(Q@t-t@Q).ravel())) for t in basis])
    independent = np.linalg.matrix_rank(commutators,tol=1e-10)
    assert 9-independent-1 == 0
    table = {str(k):indices(n,k) for k in cfg["common_generation_twist_examples"]}
    assert all(row["u"]%3==2 and row["d"]%3==2 for row in table.values())
    separate = indices(0,cfg["independent_family_degree"])
    assert list(separate.values())==[9,9,3,3]
    return {"accepted_parent_group_order":order, "inferred_unit_charge_flux_at_model_receipts":n,
            "identified_color_obstruction_mod_three":n%3,
            "twisted_parallel_adjoint_dimension":int(9-independent-1),
            "lowest_squared_internal_momentum":low_mass_sq,
            "twisted_window_counts":counts(twisted),"trivial_window_counts":counts(base),
            "identified_indices_by_k":table,"separate_internal_indices":separate,
            "old_degree_three_product_rank":ranks["3"]}


def same(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(same(v,y[k]) for k,v in x.items())
    if isinstance(x,list):
        return len(x)==len(y) and all(same(v,w) for v,w in zip(x,y))
    return math.isclose(x,y,rel_tol=2e-14,abs_tol=1e-14)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data=calculate()
    if parser.parse_args().check:
        assert same(data,read("results.json"))
        print("2908 joint color holonomies, adjoint spectra and family index checks passed")
    else:
        (HERE/"results.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
