"""Reversible conditional rearrangement powered by a pair with equal local temperatures."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def rounded(x):
    return round(float(x), 10) + 0.


def run():
    odds = 1/5
    initial_a = odds/(1+odds)
    initial_b = odds**2/(1+odds**2)
    y = (np.sqrt(101)-9)/2
    final_a = y/(1+y)
    final_b = y*y/(1+y*y)
    jump = final_a-initial_a
    t = 2*jump/(1-initial_a-initial_b)
    assert np.isclose(jump, final_b-initial_b) and 0 < t < 1
    # Index order 00,10,01,11, energies 0,1,2,3. 11->10->01->11.
    dest = np.array([0,2,3,1])
    energies = np.arange(4)
    battery_top = json.loads((HERE.parent/"../archive_2198_2240/2225/inputs.json").read_bytes())["work_top"]
    source = json.loads((HERE.parent/"2249/inputs.json").read_bytes())
    b0 = source["after_two_transactions"]["work"]
    heat_high = source["after_two_transactions"]["receiver"]
    heat_low = source["thermal_alternative"]["receiver"]
    assert heat_high-heat_low == 3
    joint_e = (energies[:,None]+np.arange(battery_top+1)).ravel()
    dim = len(joint_e)
    unitary = np.eye(dim)
    for i, target in enumerate(dest):
        if i==target:
            continue
        old = (battery_top+1)*i+b0
        new = (battery_top+1)*target+b0+i-target
        assert 0 <= b0+i-target <= battery_top and joint_e[old]==joint_e[new]
        unitary[[old,new]] = unitary[[new,old]]
    assert np.allclose(unitary.T@unitary,np.eye(dim))
    assert np.allclose(unitary*joint_e[None,:], joint_e[:,None]*unitary)
    rows = {}
    for name,c in (("most_anticorrelated",0.), ("independent",initial_a*initial_b),
                   ("largest_initial_double",initial_b)):
        initial = np.array([1-initial_a-initial_b+c,initial_a-c,initial_b-c,c])
        before = np.kron(initial,[.5,.5])
        transfer = np.eye(8,dtype=complex)
        # h=0,1 corresponds to the lower/upper pump bin; original rotor is a spectator tag.
        low_ab, upper_empty = 6, 1
        transfer[low_ab,low_ab] = transfer[upper_empty,upper_empty] = np.sqrt(1-t)
        transfer[low_ab,upper_empty] = transfer[upper_empty,low_ab] = 1j*np.sqrt(t)
        after = ((abs(transfer)**2) @ before).reshape(4,2).sum(axis=1)
        assert np.allclose(after, initial+np.array([-jump,0,0,jump]))
        initial_battery = np.eye(battery_top+1)[:,b0]
        out = ((abs(unitary)**2) @ np.kron(after,initial_battery)).reshape(4,battery_top+1)
        gain = np.arange(battery_top+1) @ out.sum(axis=0) - b0
        assert np.isclose(gain, 2*jump-initial_a-initial_b+4*c)
        minimal_final = min(np.dot(after[list(p)],energies) for p in itertools.permutations(range(4)))
        assert np.isclose(gain, after @ energies-minimal_final)
        rows[name] = {"double_initial":rounded(c), "post_populations_00_10_01_11":list(map(rounded,after)),
            "full_opportunity_average_energy_gain_in_Delta":rounded(gain),
            "battery_gains_minus_one_zero_plus_two_probabilities":list(map(rounded,
                out.sum(axis=0)[[b0-1,b0,b0+2]]))}
    eq = np.array([(1-final_a)*(1-final_b),final_a*(1-final_b),
                   final_b*(1-final_a),final_a*final_b])
    initial_joint = np.array(rows["independent"]["post_populations_00_10_01_11"])
    return {"second_common_boltzmann_ratio":rounded(y),"pulse_probability":rounded(t),
            "j":rounded(jump),"reference_product_same_marginals":list(map(rounded,eq)),
            "smallest_mean_gain_over_initial_classical_correlations":rows["most_anticorrelated"]["full_opportunity_average_energy_gain_in_Delta"],
            "distance_to_reference_product_in_independent_case_TV":rounded(abs(initial_joint-eq).sum()/2),
            "working_battery_initial":b0,"rows":rows}


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    blob = (json.dumps(run(),indent=2)+"\n").encode()
    path = HERE/"independent_results.json"
    if cli.parse_args().check:
        if json.loads(path.read_bytes())!=json.loads(blob):
            raise ValueError("changed joint-work calculation")
    else:
        path.write_bytes(blob)
    print("2253 independent",hashlib.sha256(blob).hexdigest()[:12])
