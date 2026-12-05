"""Exact finite-cell current factors, flavour moments and sequential permutation test."""

import argparse
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf-8-sig"))


def shell(size, mass):
    radius = math.isqrt(size)
    momenta = [p for p in itertools.product(range(-radius,radius+1), repeat=3)
               if sum(n*n for n in p)==size]
    component = sum(p[2]**2 for p in momenta)
    factor = sum(2*(1-Fraction(p[2]**2,size+mass**2)) for p in momenta)
    return [len(momenta), component, int(factor)]


def sequential_negative(prob):
    n = len(prob)
    perm = np.eye(n**3).reshape(n,n,n,n,n,n)
    s12 = perm.swapaxes(0,1).reshape(n**3,n**3)
    s23 = perm.swapaxes(1,2).reshape(n**3,n**3)
    p12, p23 = (np.eye(n**3)-s12)/2, (np.eye(n**3)-s23)/2
    weights = np.kron(np.kron(prob,prob),prob)
    result = np.dot(np.diag(p12@p23@p12), weights)
    assert np.isclose(result,(1-2*np.sum(prob**2)+np.sum(prob**3))/4)
    return result


def run():
    c = read("inputs.json")
    m0 = read(c["masses_and_period"])
    assert m0["periodic_box_length_over_2pi"] == 1
    mass = m0["positive_masses_scalar_dirac"][1]
    paid = read(c["two_independent_ancestor_trials"])["two_triples"]
    assert math.isclose(paid,16/531441,rel_tol=1e-4) and read(c["exact_shells"])
    shells = [shell(n,mass) for n in (9,18)]
    assert shells == [[30,90,50],[36,216,56]]
    test = []
    for charge_sq in ([Fraction(1)]*3, list(map(Fraction,c["four_flavour_squared_charges"]))):
        charges = np.array(list(map(float,charge_sq)))
        born = np.zeros(len(charges))
        born[:3] = c["example_born_schmidt_probabilities"]
        current = charges/charges.sum()
        measured = np.array([charges.sum(),born@born,current@current,current@born])
        assert np.allclose(measured,[3,.36,1/3,1/3])
        third = sum((v/sum(charge_sq))**3 for v in charge_sq)
        success = (1-Fraction(2,3)+third)/4
        assert math.isclose(sequential_negative(current),float(success))
        test.append({"squared_charges":[str(v) for v in charge_sq],
                     "current_third_moment":str(third),"sequential_joint_negative":str(success)})
    upper = c["example_born_purity_upper_bound"]
    lower = (1-math.sqrt(2*(3*upper-1)))/3
    assert math.isclose(lower**2 + 2*((1-lower)/2)**2,upper)
    pmin,pmax = c["example_current_purity_interval"]
    width = c["near_weight_radius"]
    tail = c["example_upper_bound_third_moment_minus_squared_purity"]/width**2
    assert 4*(pmin-width)>1 and 2*(pmax+width)<1-tail
    return {"momenta_count_sum_pz_squared_weight_per_unit_charge_squared": shells,
            "same_current_two_shell_ratio":56/50,
            "moments_equal_in_both_models_Q_Pborn_Pcurrent_cross":[3,.36,1/3,1/3],
            "competitors":test,"two_sequential_exchange_probability_difference":"1/243",
            "minimum_probability_of_any_unit_flavour_at_three_and_purity_cap":round(lower,10),
            "finite_example_number_of_large_current_directions":3,
            "finite_example_largest_total_current_weight_outside_band":round(tail,10),
            "old_two_birth_trial_success_probability":float(Fraction(16,531441))}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result=run()
    wire=json.dumps(result,indent=2)+"\n"
    if parser.parse_args().check:
        assert result==read("results.json")
    else:
        (HERE/"results.json").write_text(wire,encoding="utf-8")
    print("1912 main",hashlib.sha256(wire.encode()).hexdigest()[:12])
