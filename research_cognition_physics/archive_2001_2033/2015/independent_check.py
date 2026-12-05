"""Calibrate unknown swap effects with products only; test the instrument on tree partners."""

import argparse
import hashlib
from itertools import combinations, product
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
D = 3
BASIS = np.eye(D, dtype=complex)
IDENTITY = np.eye(D*D, dtype=complex)
SWAP = IDENTITY.reshape(D,D,D,D).transpose(1,0,2,3).reshape(D*D,D*D)
PLUS, MINUS = (IDENTITY+SWAP)/2, (IDENTITY-SWAP)/2
ROOT = np.exp(2j*np.pi/3)


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=2e-12)


def tidy(x):
    return round(float(np.real(x)), 12)+0.


def prob(f,rho):
    return np.trace(f @ rho).real


def projector(x):
    return np.outer(x,x.conj())


def probes():
    known = []
    for i,j in combinations(range(D),2):
        for k in range(3):
            x = (BASIS[i]+ROOT**k*BASIS[j])/np.sqrt(2)
            known.append(projector(np.kron(x,x)))
    named = [projector(np.kron(BASIS[i],BASIS[j])) for i,j in product(range(D),repeat=2)]
    s, r = sum(known)/len(known), sum(named)/len(named)
    close(s,PLUS/6)
    close(r,IDENTITY/9)
    return s,r


def scores(effect,s,r):
    same, independent = prob(effect,s), prob(effect,r)
    miss = 1-3*independent+2*same
    close(miss,prob(IDENTITY-effect,MINUS/3))
    bound = np.sqrt(max(0,6*same+3*miss))
    actual = np.max(abs(np.linalg.eigvalsh(effect-MINUS)))
    assert actual <= bound+2e-12
    return {"same_product":tidy(same),"independent_address":tidy(independent),
            "actual_uniform_minus_miss":tidy(miss),
            "worst_effect_error":tidy(actual),"certified_upper":tidy(min(1,bound))}


def calculate():
    same, independent = probes()
    twist = np.kron(np.diag([-1,1,1]),BASIS)
    fake_swap = twist @ SWAP @ twist
    fake_minus = (IDENTITY-fake_swap)/2
    for i,j in product(range(D),repeat=2):
        sample = projector(np.kron(BASIS[i],BASIS[j]))
        close(prob(fake_minus,sample),prob(MINUS,sample))
    close(fake_swap@fake_swap, IDENTITY)
    # Both preparations and readers using the same arm-dependent misalignment are invisible.
    close(prob(fake_minus,twist @ same @ twist),0)
    old = runpy.run_path(str(HERE.parent/"2009"/"independent_check.py"))
    raw,_,_ = old["prepared_leaf_pairs"](1)
    source = old["block"](raw,1)
    pair = np.kron(source,source)
    close(pair,pair[0,0]*IDENTITY)
    close(np.linalg.norm(pair)**2,(3/8)**2)
    u = np.diag([1,ROOT,ROOT**2])
    extra = np.kron(u,u)
    instrument = {}
    for name, gate in (("luders",IDENTITY),("same_unitary_on_each_packet",extra)):
        rows = {}
        for sign,p in (("plus",PLUS),("minus",MINUS)):
            k = gate @ p
            close(k.conj().T@k,p)
            close(p@k,k)
            dim = int(round(np.trace(p).real))
            sector_choi = abs(np.trace(k)/dim)**2
            real_click = abs(np.vdot(pair,k@pair))**2
            close(real_click,(3/8)**4*(dim/9)**2*sector_choi)
            rows[sign] = {"sector_partner_fidelity":tidy(sector_choi),
                          "whole_ready_two_tree_return_click":tidy(real_click)}
        instrument[name] = rows
    # Report absolute scores for an imperfection that is asymmetric between sectors.
    return {"nine_product_average_is_symmetric_mixture":True,
            "nine_independent_named_words_mix_to_I9_over_9":True,
            "effects":{name:scores(f,same,independent) for name,f in
                       (("ideal",MINUS),("relative_packet_twist",fake_minus),
                        ("finite_noise",.003*PLUS+.996*MINUS))},
            "relative_twist_when_source_dresses_same_arm_too":tidy(prob(fake_minus,twist@same@twist)),
            "full_tree_pair_preselection_for_fixed_addresses":1/64,
            "instruments":instrument}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(),indent=2)+"\n").encode("utf-8")
    path = HERE/"independent_results.json"
    if args.check:
        if path.read_bytes() != data:
            raise SystemExit("2015 independent result differs")
    else:
        path.write_bytes(data)
    print("2015 independent",hashlib.sha256(data).hexdigest()[:12])
