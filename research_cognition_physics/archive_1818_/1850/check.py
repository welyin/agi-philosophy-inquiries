"""Transport the retained recoil and read its Fourier components on the old thermal boundary."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())


def close(x, y):
    np.testing.assert_allclose(x,y,atol=2e-10,rtol=0)


def rail_response(count, shift):
    # Each site initially contains either the composite carrier A or its empty helper B.
    # One layer swaps A_i with B_i. The other swaps B_i with A_(i+1).
    sites = np.arange(count)
    identity = np.eye(2*count)
    on = identity[np.r_[count+sites,sites]]
    neighbours = (sites+1)%count
    edge = identity.copy()
    edge[count+sites] = identity[neighbours]
    edge[neighbours] = identity[count+sites]
    full = np.linalg.matrix_power(edge@on,shift)
    close(full.T@full,np.eye(2*count))
    close(full[count:,:count],0)
    momenta = np.arange(7)
    modes = np.exp(2j*np.pi*np.outer(sites,momenta)/count)/np.sqrt(count)
    moved = full[:count,:count]@modes
    phases = np.exp(-2j*np.pi*shift*momenta/count)
    close(moved,modes*phases)
    return np.diag(modes.conj().T @ moved)


def probe_probabilities(phases):
    path = (HERE/CFG["feedback"]).resolve()
    sys.path.insert(0,str(path.parent))
    try:
        program = runpy.run_path(str(path))
    finally:
        sys.path.pop(0)
    probabilities = []
    for phase in phases:
        state = np.zeros((2,2,2,2),complex)
        state[0,:,0,0] = program["PLUS"]*np.array([1,phase])
        out = program["issue_reading"](state,0.,0,(2,3))
        distribution = abs(out)**2
        close(distribution[:,:,0,1].sum()+distribution[:,:,1,0].sum(),0)
        probabilities.append(distribution[:,:,1,1].sum())
    return np.array(probabilities)


def material_readout():
    thermal = runpy.run_path(str(HERE/CFG["boundary"]))
    old = runpy.run_path(str(thermal["HERE"]/thermal["INPUTS"]["previous_boundary_code"]))
    w = thermal["embed_pairs"](old)[(4,5)]
    gate = thermal["contact"](w,math.pi/2)
    ref = np.diag([.25]*2+[.1]*5)
    heat = []
    for bit in (0,1):
        initial = np.kron(ref,np.diag([1-bit,bit]))
        final = gate@initial@gate.conj().T
        heat.append(final.diagonal()[4:].sum().real-.5)
    close(heat,[-.2,.5])
    weighted = json.loads((HERE.parent/"1847/independent_results.json").read_bytes())
    full = weighted["angles_by_transition_probability"]
    close(full["shared_1.0"]["bath_heat_over_gap"],heat[0])
    close(full["fresh_1.0"]["bath_heat_over_gap"],np.mean(heat))
    return heat


def run():
    source = runpy.run_path(str(HERE/CFG["statistics"]))
    heavy, light = source["fock"](True), source["fock"](False)
    cases = {f"{kind}_{mode}": np.array(row[mode]) for kind,row in (("heavy",heavy),("light",light))
             for mode in ("identical_pure","opposite_tags","iid_uniform_internal")}
    site_count = CFG["lattice_sites"]
    rates = np.array([probe_probabilities(rail_response(site_count,s)) for s in CFG["translations_in_sites"]])
    first, second = material_readout()
    meter = first + (second-first)*rates
    inversion = (.2+meter[0]+meter[1]-meter[2])/1.05
    close(inversion,np.isin(np.arange(7),[2,4]))
    residue = (meter[1]+.2)/.525
    close(residue,np.arange(7)%3 != 0)
    area = json.loads((HERE.parent/"1828/results.json").read_bytes())
    clock_gain = sum(area["per_label_measured_six_area"])/4 - area["old_total_area"]
    rows = {}
    for key, distribution in cases.items():
        close(distribution.sum(),1.)
        q = meter@distribution
        bins = (.2+q[0]+q[1]-q[2])/1.05
        close(bins,distribution[[2,4]].sum())
        rows[key] = {"bath_reads_over_gap": np.round(q,10).tolist(),
                     "clock_area_changes": np.round(clock_gain*q,9).tolist(),
                     "inferred_two_or_four": round(float(bins),10),
                     "nonmultiple_of_three_from_one_heat": round(float((q[1]+.2)/.525),10)}
    # Unknown Fourier components: determinant and the exact indicator on symmetric k classes.
    cosines = 1-2*rates[:,:4]
    even_pair = np.array([0.,0.,1.,0.])
    complete = np.vstack((np.ones(4),cosines))
    assert np.linalg.matrix_rank(complete) == 4
    for omitted in (1,2,3):
        kept = np.delete(complete,omitted,axis=0)
        assert np.linalg.matrix_rank(np.vstack((kept,even_pair))) == 4
    # A common selection offset acts once on the event probability. Separate offsets
    # act on the three calorimeters with the ranges of their respective responses.
    error = (3*CFG["effective_calorimeter_error_in_gaps"]/1.05
             + CFG["interference_error_per_character"] + CFG["false_or_missing_bin_conditional_TV"])
    independent_error = (3*CFG["effective_calorimeter_error_in_gaps"]/1.05
                         + CFG["interference_error_per_character"]
                         + np.ptp(meter,axis=1).sum()*CFG["false_or_missing_bin_conditional_TV"]/1.05)
    light_floor = 3/16 - 6*source["CFG"]["angle_error_radians"]
    assert 2*independent_error < light_floor
    single_error = (CFG["effective_calorimeter_error_in_gaps"] + .35*CFG["interference_error_per_character"]
                    + .525*CFG["false_or_missing_bin_conditional_TV"])
    assert 2*single_error < .525*light_floor
    return {"rows": rows,"thermal_columns_by_k": np.round(meter,10).tolist(),
            "active_local_swap_layers": [2*s for s in CFG["translations_in_sites"]],
            "common_selection_bin_error": round(error,9),
            "separate_selection_bin_error": round(float(independent_error),9),
            "light_floor_after_angle_error": round(light_floor,9),
            "single_read_total_error_over_gap": round(single_error,9),
            "single_read_minimum_heat_gap_over_gap": round(.525*light_floor,9)}


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    out = run()
    path = HERE/"results.json"
    if parser.parse_args().check:
        assert out==json.loads(path.read_bytes())
        print("1850 PASS",hashlib.sha256(path.read_bytes()).hexdigest()[:12])
    else:
        path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
