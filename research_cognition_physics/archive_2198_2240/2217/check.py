"""Keep a public total, its separated material sources and arbitrary old partners."""
import argparse
from fractions import Fraction
import importlib.util
import json
from math import comb, sqrt
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True


def thermal_pair(cfg):
    spec = importlib.util.spec_from_file_location("source2216", HERE/cfg["thermal_source"])
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    old = json.loads((HERE/cfg["source_population"]).read_bytes())
    thermal = old["material_bins_odd_gap_in_units_of_half_delta"]["1"]
    cold = float(Fraction(thermal["p_cold"]))
    angle = np.arcsin(sqrt(float(Fraction(thermal["prep_swap_probability"]))))
    initial = {(1,0,0,1):sqrt(1-cold), (1,1,0,0):sqrt(cold)}
    final = previous.exchange(previous.exchange(initial,0,1,angle),1,2,np.pi/4)
    # x=0 is L still occupied, x=1 is L empty.  Both values have L+C=1.
    local = np.array([final[(1,0,1,0)], final[(0,0,1,1)]])
    assert np.isclose(np.vdot(local,local)*(1-cold),float(Fraction(thermal["B_up"])))
    local = local/np.linalg.norm(local)
    pure = np.kron(local,local)
    one = np.array([False,True,True,False])
    prob = np.linalg.norm(pure[one])**2
    odd = pure*one/sqrt(prob)
    odd_state = np.outer(odd,odd.conj())
    target = one.astype(float)/sqrt(2)
    assert np.isclose(target @ odd_state @ target,1.)
    old_readout = np.diag(np.diag(odd_state))
    ready = json.loads((HERE/cfg["thermal_receipt"]).read_bytes())["ready_weight_all_source"]
    return {"single_depletion_given_rise":abs(local[1])**2, "one_given_double_rise":prob,
            "public_total_odd_per_original_source":ready*prob,
            "bell_fidelity_odd_total_only":float((target @ odd_state @ target).real),
            "bell_fidelity_odd_read_individuals":float((target @ old_readout @ target).real)}


def check_modular_instrument(m,n):
    # The flying message meets each material register once.  Recover only a coarse
    # function of Bob's subtotal after reading the modulus on the message.
    d = m+1
    labels = np.arange(d)
    shift = np.roll(np.eye(d),1,axis=0)
    kraus_ids, exact = [], []
    for left_word in range(2**m):
        for right_word in range(2**n):
            a, b = left_word.bit_count(),right_word.bit_count()
            msg = np.linalg.matrix_power(shift,b) @ np.linalg.matrix_power(shift,a) @ np.eye(d)[:,0]
            r = int(labels[msg==1][0])
            t = b+(r-b)%d
            assert r==t%d and t==a+b
            # Test the complete classical transcript including the comparator result.
            kraus_ids.append((r,t))
            exact.append(t)
    for t in range(m+n+1):
        assert [v==(t%d,t) for v in kraus_ids] == [v==t for v in exact]
    # A second realization, only to test what gauge structure these records select.
    all_counts = np.arange(m+n+1)
    phases = np.exp(2j*np.pi*np.outer(all_counts,all_counts)/(m+n+1))
    fourier_records = phases.conj().T @ phases[:,exact]/(m+n+1)
    np.testing.assert_allclose(fourier_records,all_counts[:,None]==exact,atol=1e-13)
    # A product input uniform over m+1 subtotal representatives at each station.
    schmidt = np.eye(d)[::-1]/sqrt(d)
    singular_values = np.linalg.svd(schmidt,compute_uv=False)
    assert np.allclose(singular_values, np.ones(d)/sqrt(d))
    # Relabel Bob's subtotal in reverse order and use two local comparison bases.
    phase = np.exp(2j*np.pi*np.outer(labels,labels)/d)/sqrt(d)
    same_z = np.diag(np.eye(d).flatten())
    bases = np.kron(phase,phase.conj())
    same_x = bases @ same_z @ bases.conj().T
    bell = np.eye(d).flatten()/sqrt(d)
    np.testing.assert_allclose(same_z @ same_x, np.outer(bell,bell),atol=1e-13)
    return {"left":m,"right":n,"coherent_dimension_single_message":d,
            "rank_test_outcome_probability":1/d,
            "conditional_fidelity_ceiling_if_one_less_dimension": (d-1)/d}


def permanent_page(accuracy):
    # A binary symmetric immutable report; each diagonal local filter is physical.
    chan = np.array([[accuracy,1-accuracy],[1-accuracy,accuracy]])
    keep = sum(np.min(row) for row in chan)
    overlap = np.sum(np.sqrt(chan[:,0]*chan[:,1]))
    for row in chan:
        monitor = np.diag(np.sqrt(row))
        restore = np.diag(np.sqrt(min(row)/row))
        assert np.linalg.norm(restore,2) <= 1+1e-12
        assert np.allclose(restore @ monitor,sqrt(min(row))*np.eye(2))
    return {"balanced_basis_guess_accuracy":accuracy,"odd_unknown_exact_restore":keep,
            "unfiltered_bell_fidelity":(1+overlap)/2}


def four_sites(p):
    basis = np.array([[int(bit) for bit in f"{word:04b}"] for word in range(16)])
    weights = basis.sum(axis=1)
    partial = basis[:,:2].sum(axis=1)
    amp = np.sqrt(p**weights*(1-p)**(4-weights))*(weights==2)
    total_two = amp @ amp
    amp /= sqrt(total_two)
    original = np.outer(amp,amp)
    recorded = original*(partial[:,None]==partial[None,:])
    assert np.allclose(recorded.diagonal(),original.diagonal())
    return {"two_given_four_ready_independent":total_two,
            "probability_of_subtotal_0_1_2_given_total_two":
                [np.sum(amp[partial==k]**2) for k in range(3)],
            "fidelity_after_public_child_subtotals":amp @ recorded @ amp,
            "conditional_exchange_contrast_lost_on_0011_0101":
                float(2*(original[3,5]-recorded[3,5]))}


def finite_window(m, failure):
    # Work with integer binomial numerators to avoid summing floating tails.
    numerators = [comb(m,j)*2**j*3**(m-j) for j in range(m+1)]
    norm = 5**m
    for size in range(1,m+2):
        amounts = [sum(numerators[left:left+size]) for left in range(m+2-size)]
        best = max(amounts)
        lost = Fraction(norm-best,norm)
        if lost <= Fraction(str(failure)):
            left = amounts.index(best)
            e = float(lost)
            return {"smaller_block":m,"exact_dimension":m+1,"accepted_interval":[left,left+size-1],
                    "modulus_for_this_interval":size,"flagged_failure_probability":e,
                    "distance_bound_including_all_old_partners":sqrt(e*(1-e))+e}
    raise AssertionError("Full subtotal range always succeeds")


def rounded(entry):
    if isinstance(entry,dict):
        return {k:rounded(v) for k,v in entry.items()}
    if isinstance(entry,list):
        return [rounded(x) for x in entry]
    if isinstance(entry,(float,np.floating)):
        return float(format(entry,".11g"))
    return entry


def main():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    pair = thermal_pair(cfg)
    page = permanent_page(cfg["example_equal_prior_payer_accuracy"])
    page["per_original_source_odd_and_unknown_restored"] = (
        pair["public_total_odd_per_original_source"]*page["odd_unknown_exact_restore"])
    out = {"thermal_pair":pair,"permanent_payer_page":page,
           "tree":four_sites(pair["single_depletion_given_rise"]),
           "exact_communication":[check_modular_instrument(m,n) for m,n in cfg["test_block_sizes"]],
           "finite_precision":finite_window(cfg["iid_thermal_block_size"],
                                            cfg["typical_flag_maximum_failure"])}
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    result = rounded(out)
    if cli.parse_args().check:
        assert result==json.loads((HERE/"results.json").read_bytes())
        print("2217 verified public source totals, reversible receipt bounds and single-message scaling.")
    else:
        print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
