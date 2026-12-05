"""Use actual old role-tree addresses, not a supplied four-spin singlet."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from check import pulse, swap, read_rulers


def compute():
    old = json.loads((Path(__file__).parents[1]/"../archive_2001_2033/2009/results.json").read_bytes())
    order = (0,2,1,3)
    addresses = [old["actual_C_ports"][i] for i in order]
    assert addresses == ["LLL","LRL","RRL","RLL"]
    words = [int("".join(str(bits[i]) for i in order),2)
             for bits in old["original_C_patterns_root_plus_minus"]]
    assert words == [5,10]
    p,r = swap(0,1),swap(1,2)
    h = sum(np.eye(16)-swap(i,j) for i in range(4) for j in range(i+1,4))/2
    energies,basis = np.linalg.eigh(h)
    projected = []
    for k, probability in [(0,1/6),(2,1/2),(3,1/3)]:
        eig = basis[:,np.isclose(energies,k)]
        branches = eig @ eig[words,:].T
        assert np.allclose(np.sum(abs(branches)**2, axis=0),probability)
        projected.append(branches)
    first,second = projected[-1].T
    assert np.allclose(first,second)
    # Arbitrary old root amplitudes with named orthogonal spectator states: no phase flag is lost.
    original = np.array([.6,.8j])
    joint = projected[-1] @ np.diag(original)
    assert np.allclose(joint.conj().T @ joint, np.outer(original.conj(),original)/3)
    one = np.array([0,1,-1,0])/np.sqrt(2)
    target = np.kron(one,one)
    spin = pulse(r,np.arctan(1/np.sqrt(2))) @ pulse(p,np.arccos(-1/3)/2) @ (np.sqrt(3)*first)
    assert np.isclose(abs(np.vdot(target,spin)),1)
    variances = []
    for direction in (1,-1):
        psi = pulse(p,np.pi/4) @ pulse(r,direction*np.pi/4) @ spin
        _,variance = read_rulers(psi,r)
        variances.append(round(variance,6))
    assert variances == [5.25,2.25]
    # In each spectral subspace the switch debits its own gap. Inversion after
    # the pulses is legitimate because all pulses preserve the accepted block.
    switched = np.zeros((16,4), dtype=complex)
    initial = np.eye(16)[:,words[0]]
    for hslot in (0,2,3):
        eig = basis[:,np.isclose(energies,hslot)]
        switched[:,3-hslot] = eig @ (eig.conj().T @ initial)
    assert np.isclose(np.vdot(switched,switched),1)
    for balance in range(4):
        assert np.allclose(h @ switched[:,balance], (3-balance)*switched[:,balance])
    assert np.allclose(h @ spin,3*spin)
    balance_history = [[0,3,0],[3,0,0],[0,3,0],[0,2,1]]
    assert all(sum(stage)==3 for stage in balance_history)
    return {"round":2434,"old_round":2009,"consumed_blanks":old["new_born_blanks_for_full_depth_three"],
            "old_spectators":old["all_other_named_leaves_kept"],"used_addresses":addresses,
            "sector_probabilities":["1/6","1/2","1/3"],"joint_input_success":"1/3",
            "mean_switch_work_in_gaps":2,"success_switch_work_in_gaps":3,
            "same_work_store_history":balance_history,
            "ruler_second_moments_conditioned_on_acceptance":variances}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    path=Path(__file__).with_name("source_results.json")
    data=(json.dumps(compute(),ensure_ascii=False,indent=2)+"\n").encode()
    if args.check or path.exists():
        assert path.read_bytes()==data
    else:
        path.write_bytes(data)
    print("2434 source",hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
