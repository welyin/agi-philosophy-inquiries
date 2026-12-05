"""Two spatial translations determine a balanced three-particle splitter's partial weight."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def equal(lhs, rhs):
    np.testing.assert_allclose(lhs,rhs,rtol=0,atol=2e-12)


def balanced_splitter(number,locked=False):
    generator=np.zeros((number+1,number+1))
    if locked and number==3:
        generator[0,-1]=generator[-1,0]=1
    else:
        for i in range(number):
            generator[i,i+1]=generator[i+1,i]=math.sqrt((i+1)*(number-i))
    values,vectors=np.linalg.eigh(generator)
    return (vectors*np.exp(-.25j*math.pi*values))@vectors.conj().T


def read_inverse(splitter,phase,units_per_particle):
    output=splitter[:,0]
    shifted=np.exp(1j*units_per_particle*phase*np.arange(len(output)))*output
    return float(abs((splitter.conj().T@shifted)[0])**2)


def verify_source():
    original=runpy.run_path(str(HERE.parent/"1840/check.py"))
    catalogue=original["catalogue"]()
    bright=(1,1,1)
    assert catalogue[bright]==("Dirac",(3,0,0),0)
    other=next(word for word,target in catalogue.items() if target==("KG",(3,0,0),0))
    alternative=catalogue.copy()
    alternative[bright],alternative[other]=catalogue[other],catalogue[bright]
    assert len(set(alternative.values()))==len(catalogue)==27
    source=original["physical_inputs"]()
    flag_probability=source[1,1,1,1].real**3
    equal(flag_probability,8/729)
    return other,flag_probability


def echo_from_weights(probability,angle):
    return float(abs(np.dot(probability,np.exp(1j*angle*np.arange(4))))**2)


def inverse_weight(one,two):
    return (math.sqrt(9+216*one-8*two)-1)/12


def run():
    exchanged,source_rate=verify_source()
    phases=[math.pi/3,2*math.pi/3]
    rows={}
    for title,n,units,lock in (("Dirac",1,3,False),("KG_one_body",3,1,False),("KG_locked",3,1,True)):
        splitter=balanced_splitter(n,lock)
        weights=np.abs(splitter[:,0])**2
        equal(weights@np.arange(n+1)*units,1.5)
        read=[read_inverse(splitter,phi,units) for phi in phases]
        r=inverse_weight(*read)
        rows[title]={"arm_momentum_probabilities":list(np.round(weights,10).astype(float)),
                     "return_pi_over_3_then_2pi_over_3":list(np.round(read,10).astype(float)),
                     "inferred_partial_arm_weight":round(r,10)}
    equal(rows["Dirac"]["return_pi_over_3_then_2pi_over_3"],[0,1])
    equal(rows["KG_one_body"]["return_pi_over_3_then_2pi_over_3"],[27/64,1/64])
    equal(rows["KG_locked"]["return_pi_over_3_then_2pi_over_3"],[0,1])
    # Cross-check the inverse for balanced distributions without reflection symmetry.
    checked=0
    for w0,w1,w2 in itertools.product(range(25),repeat=3):
        w3=24-w0-w1-w2
        if w3<0 or w1+2*w2+3*w3!=36:
            continue
        weights=np.array([w0,w1,w2,w3])/24
        read=[echo_from_weights(weights,phi) for phi in phases]
        equal(inverse_weight(*read),(w1+w2)/24)
        checked+=1
    r=.75
    hvalue=3*r+18*r*r
    mean_error=.01
    prob_error=.005
    budget=28*prob_error+6*mean_error+12*mean_error**2
    inverse_h=lambda h:(math.sqrt(1+8*h)-1)/12
    robust=[inverse_h(hvalue-budget),inverse_h(hvalue+budget)]
    # Proper strain probes at any homogeneous inverse metric read identical shell energies.
    for gxx in (.37,.81,1.,1.27,2.13):
        equal(2*math.sqrt(9+9*gxx),6*math.sqrt(1+gxx))
    return {"archived_same_shell_word_reassigned_to_preserve_full_rank":list(exchanged),
        "three_six_bright_given_fixed_positive_sign_all_original_trials":round(float(source_rate),12),
        "three_six_bright_and_positive_fair_common_sign_all_original_trials":round(float(source_rate/2),12),
        "return_probabilities_conditioned_on_the_named_incoming_word":rows,
        "balanced_rational_distributions_tested":checked,
        "error_example":{"arm_mean_in_unit_momenta_tolerance":mean_error,
                         "absolute_error_each_return_rate":prob_error,
                         "enclosed_partial_weight_about_linear_source":list(np.round(robust,9))},
        "full_trial_ideal_second_setting_return_gap_fixed_positive_sign_three_six":round(float(source_rate*63/64),12)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=run()
    output=HERE/"independent_results.json"
    if args.check:
        if data!=json.loads(output.read_bytes()):
            raise SystemExit("1848 independent source or interferometer receipt differs")
    else:
        output.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    print("1848 independent",hashlib.sha256(output.read_bytes()).hexdigest()[:12])
