"""Check a thermal parity pointer and the sharp two-receipt incompatibility."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def rounded(x):
    return np.round(np.asarray(x), 9).tolist()


def pointer(lam, penalty, beta):
    # Row is material parity (0=odd, 1=even), column is the original pointer bit.
    energies = np.array([[0., penalty+lam], [lam, penalty]])
    weights = np.exp(-beta*energies)
    f0 = -np.log(sum(weights[0]))/beta
    gap = -np.log(sum(weights[1])/sum(weights[0]))/beta
    assert abs(np.tanh(beta*gap/2) - np.tanh(beta*lam/2)*np.tanh(beta*penalty/2)) < 1e-12
    return gap, f0, sum(weights[1]) / (2*sum(weights[0])+sum(weights[1]))


def audit():
    old = json.loads((HERE/"../2319/results.json").read_bytes())
    assert old["spins_in_the_four_daughter_packets"] == 32
    assert old["static_one_leaf_pair_exchange_compression"] == "I/2"
    clock = json.loads((HERE/"inputs.json").read_bytes())
    weights = old["whole_packet_symmetric_parity_weights"]
    n = 1 + 6*clock["leaf_steps_per_arm"]
    norms = [n/4*np.linalg.norm(np.array(weights["P"])+(r-14)/4*np.array(weights["B"]))
             for r in clock["inventory_blocks"]]
    v_bound = max(norms)+1e-6  # The archived parity weights have nine fractional digits.
    lap_gap = 2-2*np.cos(np.pi/(2*clock["leaf_steps_per_arm"]+1))
    gap = lap_gap*clock["certified_clock_hopping_in_Delta"]
    tilt = 2*v_bound/(gap-2*v_bound)
    correction = v_bound**2/(gap-2*v_bound)
    lo = (np.sqrt(1-tilt**2)-np.sqrt(n)*tilt)**2
    hi = (1+np.sqrt(n)*tilt)**2*np.exp(3*np.log(1.25)*correction)+n*(n-1)*np.exp(-40)
    assert np.log(1.25)*(gap-2*v_bound)>40
    assert old["receiver_raw_three_bin_ratios"][0]*(lo/hi)**2>1.0201070
    eye = np.eye(2)
    x = np.flip(eye, axis=0)
    h = np.array([[1,1],[1,-1]])/np.sqrt(2)
    # Each of the eight leaf pair swaps is an involution on a disjoint physical pair.
    for signs in itertools.product((1,-1), repeat=8):
        wrapped = x @ h @ np.diag([1, np.prod(signs)]) @ h
        np.testing.assert_allclose(wrapped, x if np.prod(signs)==1 else eye, atol=1e-12)
    # The destination contains only material and an unbiased neutral bit. Work and
    # controls are separately registered; no eight-body static coupling is assumed.
    beta, penalty, target = 1., 2., 1.
    lam = 2*np.arctanh(np.tanh(target/2)/np.tanh(penalty/2))
    curves = [pointer(target, penalty, k*beta) for k in (1,2,3)]
    tuned = [pointer(lam, penalty, k*beta) for k in (1,2,3)]
    assert abs(tuned[0][0]-target)<1e-12 and tuned[1][0]-target > .2
    dirty = 1/(1+np.exp(beta*penalty))
    phase = np.pi/2
    memory = (1-dirty)*np.exp(-1j*phase)+dirty*np.exp(1j*phase)
    fidelity = abs((1+np.exp(1j*phase)*memory)/2)
    assert abs(fidelity-(1-dirty)) < 1e-12

    c = np.array([[1,1,1],[-1,1,1],[0,-2,1],[0,0,-3]])/np.sqrt([2,6,12])
    u0, v0 = (c[0]-c[1])/np.sqrt(2), (c[1]-c[2])/np.sqrt(2)
    assert abs(abs(u0@v0)-.5) < 1e-12
    frame = np.stack([u0,(v0-(u0@v0)*u0)/np.sqrt(1-(u0@v0)**2)],axis=1)
    pauli = np.array([x, [[0,-1j],[1j,0]], [[1,0],[0,-1]]],dtype=complex)
    proj = [frame.T @ np.outer(v,v) @ frame for v in (u0,v0)]
    a,b = (np.real(np.einsum("ij,kji->k",p,pauli)) for p in proj)
    def sharp(axis):
        return (eye + np.einsum("k,kij->ij",axis,pauli))/2
    lengths = np.array([np.linalg.norm(a+b),np.linalg.norm(a-b)])
    directions = [(a+b)/lengths[0],(a-b)/lengths[1]]
    excess = lengths.sum()-2
    mix = (lengths-excess/2)/2
    assert abs(mix.sum()-1) < 1e-12
    # First measurement returns equal bits, second returns opposite bits.
    joint = [[mix[0]*sharp(-directions[0]),mix[1]*sharp(-directions[1])],
             [mix[1]*sharp(directions[1]),mix[0]*sharp(directions[0])]]
    np.testing.assert_allclose(np.sum(joint,axis=(0,1)),eye,atol=1e-12)
    assert min(np.linalg.eigvalsh(g).min() for row in joint for g in row)>-1e-12
    achieved = [np.linalg.norm(joint[1][0]+joint[1][1]-proj[0],2),
                np.linalg.norm(joint[0][1]+joint[1][1]-proj[1],2)]
    bound = (np.sqrt(3)-1)/(4*np.sqrt(2))
    np.testing.assert_allclose(achieved,[bound,bound],atol=1e-12)
    return {"round":2320, "leaf_sign_cases": 256, "isolated_pointer_penalty":penalty,
            "registered_lambda":target, "inverse_temperatures":[1,2,3],
            "effective_gap__common_free_energy__even_occupancy":rounded(curves),
            "single_temperature_fitted_lambda":rounded(lam),
            "fitted_gap__common_free_energy__even_occupancy":rounded(tuned),
            "pulse_phase_at_which_comparison_is_made": rounded(phase),
            "initial_thermal_pointer_error":rounded(dirty),
            "retained_coherence_visibility":rounded(abs(memory)),
            "logical_partner_bell_fidelity_to_clean_gate":rounded(fidelity),
            "adjacent_transposition_even_rays_squared_overlap":rounded((u0@v0)**2),
            "total_joint_bit_incompatibility_excess":rounded(excess),
            "optimal_simultaneous_receipt_errors_for_adjacent_pair":rounded(achieved),
            "realizing_mixture_equal_opposite":rounded(mix), "experimental":False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(audit(),indent=2,allow_nan=False)+"\n").encode()
    target = HERE/"independent_results.json"
    if args.check:
        if target.read_bytes()!=raw:
            raise SystemExit("2320 independent result mismatch")
    else:
        with target.open("xb") as stream:
            stream.write(raw)
    print("2320 independent",hashlib.sha256(raw).hexdigest()[:12])
