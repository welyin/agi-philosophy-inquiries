"""Four actual spin halves, a neutral input singlet, and the shared-axis reader."""
from itertools import product
from math import pi, prod, sqrt
from pathlib import Path
import hashlib
import json
import sys

import numpy as np


def projector(columns):
    return columns @ columns.conj().T


def exchange(a, b):
    perm = list(range(4))
    perm[a], perm[b] = perm[b], perm[a]
    return np.eye(16).reshape(2, 2, 2, 2, 16).transpose(*perm, 4).reshape(16, 16)


def pulse(swap, angle):
    # Actual s_i dot s_j = SWAP/2 - I/4.
    return np.exp(1j*angle/4)*(np.cos(angle/2)*np.eye(16)-1j*np.sin(angle/2)*swap)


def axis_mixture(copies):
    addresses = list(product(range(3), repeat=copies))
    def moment(indices):
        counts = [indices.count(i) for i in range(3)]
        if any(n % 2 for n in counts):
            return 0.0
        return prod(prod(range(1, n, 2)) for n in counts)/prod(range(1, 2*copies+2, 2))
    return np.array([[moment(a+b) for b in addresses] for a in addresses])


def check():
    ix = np.eye(4)
    trip = np.column_stack([(ix[:,3]-ix[:,0])/sqrt(2), 1j*(ix[:,0]+ix[:,3])/sqrt(2),
                            (ix[:,1]+ix[:,2])/sqrt(2)])
    sing = (ix[:,1:2]-ix[:,2:3])/sqrt(2)
    source = np.kron(trip, sing)
    return_other = np.kron(sing, trip)
    both = np.kron(trip, trip)
    p_both = projector(both)
    left, right, cross = exchange(0,1), exchange(2,3), exchange(1,2)
    u = pulse(cross, pi)
    assert np.allclose(abs(source.conj().T@u@source), np.eye(3)/2)
    assert np.allclose(abs(return_other.conj().T@u@source), np.eye(3)/2)
    assert np.allclose(source.conj().T@u.conj().T@p_both@u@source, np.eye(3)/2)

    def conversion(offset=0.0):
        # Positive pair phases with net relative angles pi/2 + offset on g and i.
        good = pulse(left, 3*pi/2-offset) @ pulse(right, 3*pi/2-offset)
        initial = pulse(right, pi/2+offset)
        return u @ initial @ u @ good @ u
    unitary = conversion()
    out = unitary @ source
    assert np.allclose(p_both@out, out)
    w = both.conj().T@out
    assert np.allclose(w.conj().T@w, np.eye(3))
    assert np.allclose(w.reshape(3,3,3).swapaxes(0,1).reshape(9,3), -w)
    for offset in (0.01, 0.1, -0.2):
        raw = conversion(offset)@source
        loss = raw.conj().T@(np.eye(16)-p_both)@raw
        assert np.allclose(loss, np.eye(3)*np.sin(offset)**2/2)

    # Add a physical two-level fuel at a nonzero fixed dimer gap.
    p_one = projector(source) + projector(return_other)
    # Need only the J=1 part of TT, exactly the range of w.
    p_two = projector(out)
    z0, z1 = np.eye(2)[:,0:1], np.eye(2)[:,1:2]
    code = np.kron(p_one,z1) + np.kron(p_two,z0)
    dimer_energy = np.kron(projector(trip),ix) + np.kron(ix,projector(trip))
    total_energy = np.kron(dimer_energy,np.eye(2))+np.kron(np.eye(16),projector(z1))
    assert np.allclose(total_energy@code,2*code)
    unitary_lifted = code@unitary@code.conj().T + np.eye(32)-projector(code)
    assert np.allclose(unitary_lifted@unitary_lifted.conj().T,np.eye(32))
    assert np.allclose(total_energy@unitary_lifted,unitary_lifted@total_energy)
    assert np.allclose(unitary_lifted@np.kron(source,z1),np.kron(out,z0))
    assert np.allclose(unitary.conj().T@out,source)

    pauli_basis = np.eye(3)
    kraus = [w.reshape(3,3,3)[:,i,:] for i in range(3)]
    def channel(x):
        return sum(k@x@k.conj().T for k in kraus)
    for i,j in product(range(3),repeat=2):
        e = np.outer(pauli_basis[i],pauli_basis[j])
        all_out = (w@e@w.conj().T).reshape(3,3,3,3)
        solo = (np.trace(e)*np.eye(3)-e.T)/2
        assert np.allclose(np.trace(all_out,axis1=1,axis2=3),solo)
        assert np.allclose(np.trace(all_out,axis1=0,axis2=2),solo)
        assert np.allclose(channel(channel(e)),(np.trace(e)*np.eye(3)+e)/4)
    bell = np.eye(3).reshape(9)/sqrt(3)
    choi = sum(np.outer(y,y.conj()) for y in (np.kron(np.eye(3),k)@bell for k in kraus))
    eval_pt = np.linalg.eigvalsh(choi.reshape(3,3,3,3).swapaxes(1,3).reshape(9,9))
    assert np.allclose(eval_pt,[-1/3]+[1/6]*8)
    assert np.isclose(np.linalg.eigvalsh(choi)[-1],1/3)
    post = sum(np.kron(np.eye(3),k)@choi@np.kron(np.eye(3),k.conj().T) for k in kraus)
    assert np.isclose(bell@post@bell,1/3)

    # No direction label is drawn. Contract Haar moments with the old success map.
    aligned = axis_mixture(3)
    def convert_business(rho):
        return sum(np.kron(k,np.eye(9))@rho@np.kron(k.conj().T,np.eye(9)) for k in kraus)
    perpendicular = convert_business(aligned)
    assert np.allclose(perpendicular, (np.kron(np.eye(3),axis_mixture(2))-aligned)/2)
    read = np.zeros((3,27))
    for a,(i,p,q) in product(range(3),product(range(3),repeat=3)):
        read[a,9*i+3*p+q] = sqrt(2/27)*((int(a==p and i==q)+int(a==q and i==p))/2)
    probs = [np.trace(read@rho@read.T).real for rho in
             (aligned,perpendicular,convert_business(perpendicular))]
    assert np.allclose(probs,[2/27,0,1/27])
    return {
        "hardware": "input triplet, independent pair singlet, named leaf contacts (23,12,34)",
        "leaf_count_with_two_program_triplets_excluding_writer_and_original_purification": 8,
        "pulse_angles_in_time_order_Jt_over_hbar": ["pi on 23","3pi/2 on both 12 and 34",
                                                     "pi on 23","pi/2 on 34","pi on 23"],
        "exposure_parallel_phases_in_units_hbar_over_J": "5pi",
        "single_swap_TT_TS_ST_probabilities": ["1/2","1/4","1/4"],
        "five_panel_TT_probability_all_ready": 1,
        "joint_return_fidelity": 1,
        "single_output_choi_partial_transpose_spectrum": ["-1/3", "1/6 (multiplicity 8)"],
        "best_single_output_deterministic_recovery_entanglement_fidelity": "1/3",
        "common_phase_error_delta_ideal_TT_failure": "sin(delta)^2/2",
        "trigger_aligned_one_conversion_two_conversions_all_ready": ["2/27",0,"1/27"],
        "positive_heat_at_g_3_over_4_same_three_cases": ["1/18",0,"1/36"],
        "net_converter_energy_per_conversion_at_dimer_gap_Delta": "Delta, separately from the 3J_E heat bit"
    }


if __name__ == "__main__":
    result = (json.dumps(check(),indent=2)+"\n").encode()
    path = Path(__file__).with_name("independent_results.json")
    if sys.argv[1:] == ["--check"]:
        assert path.read_bytes()==result
    elif not sys.argv[1:]:
        with path.open("xb") as target:
            target.write(result)
    else:
        raise SystemExit("Usage: independent_check.py [--check]")
    print(hashlib.sha256(result).hexdigest()[:12])
