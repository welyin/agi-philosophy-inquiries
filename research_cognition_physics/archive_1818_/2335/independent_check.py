"""Dimer-locked absolute gaps in molecular chains and a trace test for the Ge data."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def rounded(x):
    a = np.asarray(x)
    if a.ndim:
        return [rounded(y) for y in a]
    return round(float(np.real(a)),8) or 0.


def block(n, pairs, exchange, local_fields, phase, k):
    states = [bits for bits in range(2**n) if bits.bit_count()==k]
    index = {bits:j for j,bits in enumerate(states)}
    h = np.zeros((len(index),len(index)),complex)
    for col,bits in enumerate(states):
        z = np.array([((bits>>i)&1)-.5 for i in range(n)])
        h[col,col] = z @ local_fields
        for (i,j),v,angle in zip(pairs,exchange,phase):
            h[col,col] += v*z[i]*z[j]
            if z[i]!=z[j]:
                sign = 1 if z[i]>0 else -1
                h[index[bits^(1<<i)^(1<<j)],col] += v*.5*np.exp(1j*angle*sign)
    np.testing.assert_allclose(h,h.conj().T)
    return h


def molecular(cfg):
    lengths = cfg["length"]
    exp = np.array(cfg["authors_reported_lowest_excitations_meV"])
    gaps = []
    for n in lengths:
        bonds = [(i,i+1) for i in range(n-1)]
        e = np.linalg.eigvalsh(block(n,bonds,np.ones(n-1),np.zeros(n),np.zeros(n-1),n//2))
        gaps.append(e[1]-e[0])
    gaps = np.array(gaps)
    locked = exp[0]*gaps
    np.testing.assert_allclose(gaps[:2],[1,(1+np.sqrt(3)-np.sqrt(2))/2])
    ds = [abs(exp[i]*gaps[j]-exp[j]*gaps[i])/(gaps[i]+gaps[j])
          for i,j in combinations(range(3),2)]
    i,j = list(combinations(range(3),2))[int(np.argmax(ds))]
    best = (exp[i]+exp[j])/(gaps[i]+gaps[j])
    assert np.isclose(max(ds),max(abs(exp-best*gaps)))
    return {"gap_per_J":rounded(gaps),"locked_prediction_meV":rounded(locked),
            "observed_minus_locked_meV":rounded(exp-locked),
            "J_needed_separately_meV":rounded(exp/gaps),
            "free_shared_J_minimax_meV":rounded(best),
            "minimal_common_additive_tolerance_meV":rounded(max(ds)),
            "minimax_binding_lengths":[lengths[i],lengths[j]],
            "minimum_one_of_five_bond_shifts_if_all_hexamer_error_is_bilinear_meV":rounded(abs(exp[-1]-locked[-1])/5),
            "minimum_hexamer_nonconstant_operator_norm_if_central_values_exact_meV":rounded(abs(exp[-1]-locked[-1])/2)}


def trace_test(cfg):
    order = np.array(cfg["declared_chain_order"])-1
    bonds = list(zip(order[:-1],order[1:]))
    # Invented frequencies solely to verify the trace theorem for disordered onsite fields
    # and spin-preserving but complex hopping; they are not readings from the Ge equipment.
    exchange = np.array([2.,3.,5.,7.,11.,13.,17.])
    fields = np.arange(8)*1.23+31.
    phase = np.arange(7)*.29
    eig = [np.linalg.eigvalsh(block(8,bonds,exchange,fields,phase,k)) for k in range(3)]
    m1,m2 = [e-eig[0][0] for e in eig[1:]]
    rhs = sum(exchange)
    lhs = sum(m2)-7*sum(m1)
    assert np.isclose(lhs,rhs)
    # This second-bond perturbation is not distinguishable from a first-bond one by the trace.
    exchange_alt = exchange.copy()
    exchange_alt[:2] += [1,-1]
    changed = [np.linalg.eigvalsh(block(8,bonds,exchange_alt,fields,phase,k)) for k in range(3)]
    la = sum(changed[2]-changed[0][0])-7*sum(changed[1]-changed[0][0])
    assert np.isclose(la,lhs) and not np.allclose(eig[1]-eig[0][0],changed[1]-changed[0][0])
    return {"sector_sizes":[len(e) for e in eig],"model_test_sum_J":rounded(rhs),
            "model_test_combination_of_sums":rounded(lhs),"systematic_single_line_error_multiplier":28+7*8,
            "model_error_multiplier_if_each_absolute_level_shift_at_most_v":28+56+28,
            "isolated_frequency_sampling_fourier_grid_MHz":1/cfg["individual_ramsey_duration_us"],
            "actual_Ge_manifold_residual_available":False}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    arg=parser.parse_args()
    cfg=json.loads((HERE/"independent_source_data.json").read_bytes())
    results={"round":2335,"molecular_primary_data":molecular(cfg["molecular_open_chains"]),
             "germanium_eligibility":trace_test(cfg["germanium"])}
    raw=(json.dumps(results,indent=2,allow_nan=False)+"\n").encode()
    out=HERE/"independent_results.json"
    if arg.check:
        if out.read_bytes()!=raw:
            raise SystemExit("2335 independent mismatch")
    else:
        with out.open("xb") as stream:
            stream.write(raw)
    print("2335 independent",sha256(raw).hexdigest()[:12])
