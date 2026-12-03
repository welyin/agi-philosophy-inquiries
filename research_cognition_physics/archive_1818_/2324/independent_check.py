"""Verify a stock-assisted classical relay and two local tests of the retained Choi state."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def rounded(x):
    return np.round(np.asarray(x), 10).tolist()


def remote_gate(phi):
    u = np.diag([1,1,1,np.exp(1j*phi)])
    ops = np.zeros((2,2,4,4),complex)
    # x is the Z record at the left auxiliary, y the X record at the right.
    for control in range(2):
        for target in range(2):
            slot = 2*control+target
            for e in range(2):
                x = e^control
                right = e^x
                for y in range(2):
                    amp = .5 * np.exp(1j*phi*right*target) * (-1)**(y*right)
                    ops[x,y,slot,slot] += amp * (-1)**(control*y)
    for op in ops.reshape(4,4,4):
        np.testing.assert_allclose(op,u/2,atol=1e-12)
    return u,ops


def choi(u):
    # Local party A owns A',A; local party B owns B,B'. Each pair began local.
    v = np.zeros((2,2,2,2),complex)
    for a in range(2):
        for b in range(2):
            v[a,a,b,b] = u[2*a+b,2*a+b]/2
    return v.reshape(16)


def kron_all(seq):
    result = np.array([[1.]])
    for factor in seq:
        result = np.kron(result,factor)
    return result


def audit():
    previous = json.loads((HERE/"../2322/results.json").read_bytes())
    assert previous["resonant_contact"]["inventory"] == 10
    modes = json.loads((HERE/"results.json").read_bytes())
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    phi = -modes["mixed_ground_energy_in_hbar_omega"]*cfg["return_time_in_inverse_omega"]
    assert abs(phi-np.pi/8) < 1e-12
    assert any(abs(item["mixed_phase"]-phi)<1e-7 and item["one_probe_visibility"]>.999999
               for item in modes["same_initial_vacuum_analytic_predictions"])
    u,ops = remote_gate(phi)
    state = choi(u)
    schmidt = np.linalg.svd(state.reshape(4,4),compute_uv=False)
    p = np.cos(phi/4)**2
    np.testing.assert_allclose(schmidt[:2]**2,[p,1-p],atol=1e-12)
    # A permanent Z-control copy multiplies the cross-control terms by overlap mu.
    overlap=.6
    branches=state.reshape(2,8)
    dephased=np.outer(state,state.conj())
    dephased[:8,8:]*=overlap
    dephased[8:,:8]*=overlap
    f=float(np.vdot(state,dephased@state).real)
    assert abs(f-(1+overlap)/2)<1e-12 and abs(np.linalg.norm(branches[0])**2-.5)<1e-12
    # Eight closed cycles on the same object; independently align the local phases.
    cz=np.linalg.matrix_power(u,8)
    target=choi(cz)
    unit=np.eye(2)
    x=np.flip(unit,axis=0)
    z=np.diag([1.,-1.])
    signs=[kron_all((x,x,z,unit)),kron_all((z,z,unit,unit)),
           kron_all((unit,z,x,x)),kron_all((unit,unit,z,z))]
    positives=[(np.eye(16)+s)/2 for s in signs]
    first=positives[0]@positives[3]
    second=positives[1]@positives[2]
    np.testing.assert_allclose(first@second,np.outer(target,target.conj()),atol=1e-12)
    assert np.linalg.eigvalsh(np.eye(16)-first-second+first@second).min()>-1e-12
    double=np.kron(target.reshape(4,4),target.reshape(4,4))
    spectrum=np.linalg.svd(double,compute_uv=False)**2
    np.testing.assert_allclose(spectrum[:4],np.full(4,.25),atol=1e-12)
    reduced=np.outer([1,1],[1,1])/2
    rotated=u[2:,2:]@reduced@u[2:,2:].conj().T
    distance=sum(abs(np.linalg.eigvalsh(rotated-reduced)))/2
    assert abs(distance-np.sin(phi/2))<1e-12
    return {"round":2324,"controlled_phase_per_clean_cycle":rounded(phi),
            "schmidt_probabilities_one_use":rounded(schmidt[:2]**2),
            "four_public_transcript_probabilities":rounded(np.linalg.norm(ops,axis=(2,3))**2/4),
            "which_path_overlap":overlap,"partner_fidelity_if_permanent_which_path_log":rounded(f),
            "fresh_bit_trace_distance_each_direction":rounded(distance),
            "equal_prior_correct_guess_each_direction":rounded((1+distance)/2),
            "one_stock_bell_max_joint_fidelity_two_independent_raw_uses":rounded(p*p+p*(1-p)),
            "one_stock_bell_max_joint_fidelity_two_independent_eight_cycle_gates":rounded(sum(spectrum[:2])),
            "two_stabilizer_group_example_each_at_least":.95,"conditional_example_joint_fidelity_lower":.90,
            "ideal_full_cycles_for_two_eight_cycle_gates":16,
            "assumptions":"Complete independent local Bell preparations and sealed partners; no uncounted entanglement across the tested cut; controlled returns; actual delivered denominators.",
            "experimental":False}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(audit(),indent=2,allow_nan=False)+"\n").encode()
    dest=HERE/"independent_results.json"
    if args.check:
        if dest.read_bytes()!=raw:
            raise SystemExit("2324 independent result mismatch")
    else:
        with dest.open("xb") as stream:
            stream.write(raw)
    print("2324 independent",hashlib.sha256(raw).hexdigest()[:12])
