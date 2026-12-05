"""The actual conversion pulse, common-rung instrument, remote carrier and old partner."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
READ = lambda path: json.loads(path.read_text(encoding="utf-8"))


def pulse(state, phases, angle, inverse):
    result = state.copy()
    rungs = state.shape[2]-1
    hopping = (1j if inverse else -1j)*math.sin(angle)
    for flavor, shift in enumerate((1,0)):
        source = state[0,flavor,:rungs]
        target = state[1,flavor,shift:shift+rungs]
        phase = np.exp(1j*phases[flavor])
        result[0,flavor,:rungs] = math.cos(angle)*source + hopping*phase.conjugate()*target
        result[1,flavor,shift:shift+rungs] = math.cos(angle)*target + hopping*phase*source
    return result


def initial(word, rungs):
    state = np.zeros((2,2,rungs+1,word.shape[-1]),dtype=complex)
    state[0,:,:rungs] = word[:,None,:]/math.sqrt(rungs)
    return state


def success(state, role, lo, hi):
    kept = np.zeros_like(state)
    kept[role,:,lo:hi+1] = state[role,:,lo:hi+1]
    return kept


def remote_density(state, role, *, leak_flavor=False):
    block = state[role].copy().transpose(0,2,1)
    dim = block.shape[1]
    columns = block.reshape(2*dim,-1)
    rho = columns@columns.conj().T
    if leak_flavor:
        rho[:dim,dim:] = 0.
        rho[dim:,:dim] = 0.
    return rho


def fidelity(rho, vector):
    vector = vector.reshape(-1)
    return float(np.vdot(vector,rho@vector).real/np.trace(rho).real)


def norm2(state):
    return float(np.vdot(state,state).real)


def exact_chain(word, n, phases, angle):
    state = initial(word,n)
    lo, hi = 0, n-1
    records = []
    for m in range(1,n):
        forward = (m % 2 == 1)
        state_after = pulse(state,phases,angle,inverse=not forward)
        assert abs(norm2(state_after)-norm2(state)) < 4e-14
        role = int(forward)
        lo += int(forward)
        hi -= int(not forward)
        state = success(state_after,role,lo,hi)
        ideal = word*np.exp(1j*phases[:,None]) if forward else word
        p = norm2(state)
        expected = math.sin(angle)**(2*m)*(n-m)/n
        assert abs(p-expected) < 4e-14
        rho = remote_density(state,role)
        ideal_column = ideal.reshape(-1)
        gap = np.linalg.norm(rho/p-np.outer(ideal_column,ideal_column.conj()),ord="nuc")/2
        assert gap < 2e-13
        records.append({"successful_calls":m,"rungs_left":[lo,hi],"whole_trial_success":p})
    return records


def test_material(config):
    n=config["occupied_input_rungs"]
    angle=config["pulse_angle"]
    phases=np.array(config["holdout_flavor_phases_rad"])
    word=np.eye(2)/math.sqrt(2)
    start=initial(word,n)
    after=pulse(start,phases,angle,inverse=False)
    all_converted=success(after,1,0,n)
    ideal=word*np.exp(1j*phases[:,None])
    keep=success(after,1,1,n-1)
    returned=success(pulse(keep,phases,angle,inverse=True),0,1,n-2)
    rho=remote_density(keep,1)
    flagged=remote_density(keep,1,leak_flavor=True)
    # Finer, permanently recorded output rung: it factors on the forward
    # successful state. It changes what the same storage can do on the return.
    return_with_rung_log=np.zeros_like(remote_density(returned,0))
    forward_with_rung_log=np.zeros_like(rho)
    for rung in range(1,n):
        tagged=success(keep,1,rung,rung)
        forward_with_rung_log+=remote_density(tagged,1)
        branch=success(pulse(tagged,phases,angle,inverse=True),0,1,n-2)
        return_with_rung_log+=remote_density(branch,0)
    p1,p2=norm2(keep),norm2(returned)
    assert abs(p1-2/5)<1e-13 and abs(p2-3/20)<1e-13
    assert np.allclose(rho,forward_with_rung_log)
    assert abs(np.trace(return_with_rung_log).real-p2)<1e-13
    assert abs(fidelity(return_with_rung_log,word)-.5)<1e-13
    assert abs(fidelity(flagged,ideal)-.5)<1e-13
    rng=np.random.default_rng(config["seed"])
    test=rng.normal(size=(2,3))+1j*rng.normal(size=(2,3))
    test/=np.linalg.norm(test)
    chains={str(m):exact_chain(test,m,phases,angle) for m in config["replay_sizes"]}
    old=READ(HERE/config["old_result"])
    prior=READ(HERE/config["prior_material"])
    assert isinstance(prior,dict)
    assert abs(old["source_bank_visibility"]-(n-1)/n)<1e-14
    error=config["illustrative_half_diamond_error_per_complete_instrument"]
    return {"original_conversion_rate":norm2(all_converted),
            "original_unfiltered_forward_Bell_fidelity":fidelity(remote_density(all_converted,1),ideal),
            "forward_all_trials_success":p1,"reverse_given_forward":p2/p1,"total_roundtrip_success":p2,
            "raw_outcome_probabilities":{"first_not_converted":1-norm2(all_converted),
                "first_converted_outside_window":norm2(all_converted)-p1,"reverse_not_converted":p1/2,
                "reverse_converted_outside_window":p1/2-p2,"both_good":p2},
            "corrected_forward_Bell_fidelity":fidelity(rho,ideal),"returned_Bell_fidelity":fidelity(remote_density(returned,0),word),
            "same_probability_with_hidden_flavor_record_Bell_fidelity":fidelity(flagged,ideal),
            "fine_final_rung_record_forward_Bell_fidelity":fidelity(forward_with_rung_log,ideal),
            "fine_final_rung_record_roundtrip_Bell_fidelity":fidelity(return_with_rung_log,word),
            "input_and_returned_work_mean_in_rungs":[(n-1)/2,(n-1)/2],
            "input_and_returned_work_variance_in_rungs_squared":[(n*n-1)/12,((n-2)**2-1)/12],
            "returned_work_fidelity_to_initial":(n-2)/n,"five_rung_chain":chains[str(n)],
            "finite_rung_other_partner_replays":chains,
            "illustrative_conditional_error_upper_forward":error/(p1-error),
            "illustrative_conditional_error_upper_roundtrip":2*error/(p2-2*error)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    computed=test_material(READ(HERE/"inputs.json"))
    target=HERE/"results.json"
    if args.check:
        previous=READ(target)
        def compare(x,y):
            if isinstance(x,dict):
                assert x.keys()==y.keys()
                for key in x: compare(x[key],y[key])
            elif isinstance(x,list):
                assert len(x)==len(y)
                for a,b in zip(x,y): compare(a,b)
            else: np.testing.assert_allclose(x,y,rtol=2e-12,atol=2e-14)
        compare(computed,previous)
    else:
        target.write_text(json.dumps(computed,indent=2)+"\n",encoding="utf-8")
    print("2848: original pulse, coarse success, spent work, public histories and two leakage controls passed")
