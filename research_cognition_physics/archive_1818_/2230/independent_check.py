"""Fixed role 0. Count every thermal attempt and compare two actual recoil/work outputs."""
import argparse
import cmath
import json
import math
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = json.loads((HERE.parent/"2225/inputs.json").read_bytes())
ROTOR = json.loads((HERE.parent/"2227/inputs.json").read_bytes())
LEVEL = SOURCE["matter_levels"]
DEBIT = LEVEL["B_daughter"]-LEVEL["A_daughter"]
EMIT = LEVEL["A_parent"]-LEVEL["A_daughter"]
STEPS = ROTOR["recoil_steps_for_early_and_late"]


def gibbs(top, q):
    weights = [Fraction(*q)**n for n in range(top+1)]
    return [x/sum(weights) for x in weights]


def endpoint(n, r, k):
    # Both rotors start at rest. In role 0 radiation is emitted before payment.
    w = n-DEBIT-k*k
    rad = r+EMIT
    if w < 0 or rad > SOURCE["radiation_top"]:
        return None
    assert LEVEL["A_parent"]+n+r == LEVEL["B_daughter"]+w+rad+k*k
    return (k,-k,w)


def compare(density, other):
    return sum(value.conjugate()*other.get(key,0.) for key,value in density.items()).real


def outgoing(prior, amps, coherent):
    """Spin is measured in X and both results are used after the physical angular pulse."""
    complete, rotor_only = defaultdict(complex), defaultdict(complex)
    for n,prob in prior:
        states = [endpoint(n,0,k) for k in STEPS]
        for outcome in (0,1):
            # The two possible j differ by three. Rotate the first rotor on the minus result.
            # Four registered positive pi/4 pulses suffice: the gap in j is odd.
            angle = outcome*4*math.pi*Fraction(*ROTOR["angular_probe_offsets_in_units_of_pi"][0])
            terms = [a*((-1)**(outcome*branch))*cmath.exp(1j*angle*k)/math.sqrt(2)
                     for branch,(a,k) in enumerate(zip(amps,STEPS))]
            assert abs(sum(abs(a)**2 for a in terms)-.5) < 1e-12
            for a, left in enumerate(states):
                for b, right in enumerate(states):
                    if not coherent and a != b:
                        continue
                    rho = float(prob)*terms[a]*terms[b].conjugate()
                    complete[left,right] += rho
                    if left[2] == right[2]:
                        rotor_only[left[:2],right[:2]] += rho
    assert abs(sum(v for (a,b),v in complete.items() if a==b)-1) < 1e-12
    return complete,rotor_only


def audit(prior):
    eig = (1.,0.)
    plus = (2**-.5,2**-.5)
    minus = (2**-.5,-2**-.5)
    kappa = float(sum(p*p for _,p in prior))
    result = {}
    for coherent in (True,False):
        calibration,_ = outgoing(prior,eig,coherent)
        same, reduced = outgoing(prior,plus,coherent)
        other, reduced_other = outgoing(prior,minus,coherent)
        assert all(abs(v-reduced_other.get(key,0.)) < 1e-12 for key,v in reduced.items())
        reads = [compare(calibration,calibration),compare(same,same),compare(same,other)]
        goal = [kappa,kappa,0.] if coherent else [kappa,kappa/2,kappa/2]
        assert max(abs(a-b) for a,b in zip(reads,goal)) < 1e-12
        result["coherent" if coherent else "measured_then_routed"] = [round(x,12)+0. for x in reads]
        if coherent:
            # A shared fair Z on both copies preserves both SWAP readings.
            mixed = {key:(same.get(key,0.)+other.get(key,0.))/2 for key in same.keys()|other.keys()}
            stable_same = (compare(same,same)+compare(other,other))/2
            stable_opposite = (compare(same,other)+compare(other,same))/2
            assert abs(stable_same-stable_opposite-kappa) < 1e-12
            assert abs(compare(mixed,mixed)-kappa/2) < 1e-12
            result["shared_unknown_fair_Z_same_opposite_one_copy_Bell"] = [
                clean(stable_same),clean(stable_opposite),.5]
    return result


def clean(x):
    return round(float(x),12)


def run():
    assert DEBIT == 3 and EMIT == 6 and STEPS == [2,-1]
    pw = gibbs(SOURCE["work_top"], SOURCE["gibbs_ratio_work"])
    pr = gibbs(SOURCE["radiation_top"], SOURCE["gibbs_ratio_radiation"])
    accepted, union = [Fraction(),Fraction()], Fraction()
    for n,pn in enumerate(pw):
        for r,qr in enumerate(pr):
            allowed = [endpoint(n,r,k) is not None for k in STEPS]
            assert not allowed[0] or allowed[1]
            for i,valid in enumerate(allowed):
                if valid:
                    accepted[i] += pn*qr
            if any(allowed):
                union += pn*qr
    plus,minus = accepted
    assert union == minus and plus > 0
    common = [(n,p) for n,p in enumerate(pw) if endpoint(n,0,STEPS[0]) is not None]
    norm = sum(p for _,p in common)
    prior = [(n,p/norm) for n,p in common]
    kappa = sum(p*p for _,p in prior)
    worst_fake = [plus/2,minus-plus/2]
    assert sum(worst_fake)==union
    return {"role0_outputs_at_n9_r0":[list(endpoint(9,0,k)) for k in STEPS],
            "radiation_after_one_transaction_at_r0":EMIT,
            "correct_sign_yields_over_all_thermal_trials":[clean(x) for x in accepted],
            "maximum_sum_under_precommitted_k_with_veto":clean(union),
            "a_perfect_conditional_sign_fake_unconditional_yields":[clean(x) for x in worst_fake],
            "uniform_detection_threshold_against_selection_only":clean(union/sum(accepted)),
            "known_work_9_swap_eigen_sameX_oppositeX":audit([(9,Fraction(1))]),
            "thermal_common_ready_swap_eigen_sameX_oppositeX":audit(prior),
            "same_initial_work_probability_on_two_qualified_trials":clean(kappa),
            "two_common_ready_from_all_thermal_trials":clean(plus**2),
            "sign_weighted_all_attempt_swap_contrast_coherent":clean(plus**2*kappa),
            "after_two_independent_one_third_singlet_preparations":clean(plus**2*kappa/9)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    result = run()
    if cli.parse_args().check:
        assert result == json.loads((HERE/"independent_results.json").read_bytes())
        print("2230 independent: checked full thermal yields and same-material rotor/work comparisons.")
    else:
        print(json.dumps(result,indent=2))
