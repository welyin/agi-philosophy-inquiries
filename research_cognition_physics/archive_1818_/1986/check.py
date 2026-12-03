"""Finite sign-selection protocols using the original resonant thermal exchange."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
HAD = np.array([[1., 1.], [1., -1.]])/math.sqrt(2)
PLUS = HAD[:, 0]
PSI = np.array([0, 1, 1, 0])/math.sqrt(2)
DARK = np.array([0, 1, -1, 0])/math.sqrt(2)
I = np.eye(2)


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1.e-12, rtol=0)


def gates(config, theta):
    src = HERE/config["heat_gate_source"]
    meta = json.loads(src.read_bytes())
    source = src.parent/meta["material_pulse"]
    old = runpy.run_path(str(source.with_name("check.py")))
    data = json.loads(source.read_bytes())
    assert data["angles_rad"]["A"] == "pi/3" and data["probability_excited_B"] == .25
    # Use the registration of 1985: neutral 1, not neutral 0, controls the contact.
    indices = [old["LABELS"].index((1-z, r, 1-r, 0)) for z, r in product(range(2), repeat=2)]
    full = old["gate"](old["Z"], 2, theta)
    block = full[np.ix_(indices, indices)]
    close(block.conj().T @ block, np.eye(4))
    actual = {}
    for s in (-1, 1):
        embed = np.kron(I, np.array([[1.], [s]])/math.sqrt(2))
        op = embed.conj().T @ block @ embed
        close(block@embed, embed@op)
        close(op, np.diag([1, np.exp(-1j*theta*s)]))
        actual[s] = op
    return actual


def comparisons(config):
    fixed = gates(config, math.pi/3)
    retimed = gates(config, math.pi/2)
    pair_results = {}
    mask = np.diag([1, 1, 0, 1])  # postselected clear tag of a reversible mark on word 10
    plus2 = np.kron(PLUS, PLUS)
    for s, t in product((-1, 1), repeat=2):
        different = abs(np.vdot(DARK, np.kron(fixed[s], fixed[t])@PSI))**2
        relative = fixed[t].conj().T@fixed[s]
        tagged = np.kron(relative, relative)@mask@plus2
        same = abs(np.vdot(plus2, tagged))**2
        pi_two = abs((HAD@retimed[t]@retimed[s]@PLUS)[1])**2
        close([different, same, pi_two], [.75*(s!=t), (9/16)*(s==t), int(s==t)])
        pair_results[str((s,t))] = [different, same, pi_two]
    return pair_results


def pure_majority(n):
    return F(sum(math.comb(n,k)*3**(n-k) for k in range(n//2+1,n+1)),4**n)


def pivot(n):
    # Integers compare the two likelihoods exactly, including the unequal priors.
    m = n-1
    numerator, first_opposite = 0, None
    for k in range(m+1):
        good = 3*3**k*13**(m-k)
        bad = 9**k*7**(m-k)
        if bad > good and first_opposite is None:
            first_opposite = k
        numerator += math.comb(m,k)*min(good, bad)
    assert first_opposite is None or first_opposite > 0
    return F(numerator,4*16**m), first_opposite


def first_budget(target, loss):
    return next(n for n in range(1, 401, 2) if loss(n) <= target)


def common_inputs(config):
    population = {int(k): F(v) for k,v in config["pairwise_sharp_population"].items()}
    def mean(fn):
        return sum(p*fn(k) for k,p in population.items())
    n, p, q = 7, F(1,4), F(3,4)
    close(float(mean(lambda k: k)), 7/4)
    assert mean(lambda k:k*(k-1)) == n*(n-1)*p*p
    certificate = lambda k:F((k-1)*(k-2),6)
    assert all(certificate(k) >= int(k>=4) for k in range(8))
    assert mean(certificate)==mean(lambda k:int(k>=4))==F(3,16)
    dark = mean(lambda k:q*2*k*(n-k)/(n*(n-1)))
    both = mean(lambda k:q*q*4*k*(k-1)*(n-k)*(n-k-1)/math.prod(range(n-3,n+1)))
    assert dark == F(9,32) and both == F(9,160)
    v=n*n*p*(1-p)-n*(n-1)*dark/(2*q)
    assert v==F(3*n,16)
    return {"mean_dark_one_pair":float(dark),"dark_two_disjoint_pairs_IID":float(dark**2),
            "dark_two_disjoint_pairs_pairwise_sharp_example":float(both),
            "variance_from_observable":float(v),"worst_seven_majority_error":float(mean(certificate)),
            "same_sign_all_seven_error":float(p)}


def calculate(config):
    pairs = comparisons(config)
    budgets = {}
    for target_ in config["requested_orientation_errors"]:
        target = F(str(target_))
        n = first_budget(target, lambda k:pivot(k)[0])
        n0 = first_budget(target, pure_majority)
        e = pivot(n)[0]
        budgets[str(target_)] = {"pi_over_three_pivot_odd_inventory":n,
                "pivot_uses_of_old_contact":2*(n-1),"pivot_actual_error":float(e),
                "dark_two_independently_selected_materials":float(F(3,2)*e*(1-e)),
                "pi_over_two_exact_majority_odd_inventory":n0,
                "exact_comparison_majority_error":float(pure_majority(n0))}
    small = {}
    for n in config["examples_n"]:
        e,k = pivot(n)
        small[str(n)]={"single_flag_pivot_error":float(e),"choose_first_dark_from_count":k,
                "perfect_comparison_majority_error":float(pure_majority(n))}
    r = config["fixed_pair_comparison_rounds"]
    return {"comparator_rows_dark_equalcert_retimed_same":pairs,
            "single_flag_pivot_vs_exact_majority":small,"iid_budgets":budgets,
            "two_sided_certificate":{"expected_rounds_same":16/9,"expected_rounds_different":4/3,
                "max_pair_erasure_at_cutoff":(7/16)**r,
                "max_any_erasure_six_comparisons":6*(7/16)**r},
            "prior_test":common_inputs(config)}


def tidy(value):
    if isinstance(value,dict):
        return {key:tidy(item) for key,item in value.items()}
    if isinstance(value,list):
        return [tidy(item) for item in value]
    if isinstance(value,(float,np.floating)):
        return round(float(value),13) or 0.
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result = tidy(calculate(json.loads((HERE/"inputs.json").read_bytes())))
    payload = (json.dumps(result,indent=2,sort_keys=True)+"\n").encode()
    if parser.parse_args().check:
        if json.loads((HERE/"results.json").read_bytes())!=result:
            raise SystemExit("stored results differ")
    else:
        (HERE/"results.json").write_bytes(payload)
    print("1986 verified",sha256(payload).hexdigest()[:12])
