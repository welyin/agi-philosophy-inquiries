"""Use the old thermal exchange itself as a stored sign for the seed phase."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE=Path(__file__).resolve().parent
X=np.array([[0.,1.],[1.,0.]])
I=np.eye(2)


def calculate():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    src=HERE/cfg["material_pulse"]
    setup=json.loads(src.read_bytes())
    api=runpy.run_path(str(src.with_name("check.py")))
    loading=HERE/cfg["neutral_loading"]
    loader=runpy.run_path(str(loading.with_name("check.py")))
    old=loader["physical_birth_return"](json.loads(loading.read_bytes()))
    assert old["verified_columns_including_nonblank_relation"]==8
    theta=math.pi/3
    assert setup["angles_rad"]["A"]=="pi/3"
    epsilon=setup["probability_excited_B"]
    assert epsilon==.25
    # Exact original 16-dimensional gate on the old RF and heat site A.
    # B is left as spectator here. Reverse the neutral control labels by X.
    full=api["gate"](api["Z"],2,theta)
    keys=api["LABELS"]
    idx=[keys.index((s,r,1-r,0)) for s in (0,1) for r in (0,1)]
    ready=full[np.ix_(idx,idx)]
    np.testing.assert_allclose(ready.conj().T@ready,np.eye(4),atol=1e-13)
    gate=np.kron(X,I)@ready@np.kron(X,I)
    eig=[np.array([1.,s])/math.sqrt(2) for s in (-1,1)]
    Ds=[]
    for sign,vec in zip((-1,1),eig):
        encoder=np.kron(I,vec[:,None])
        D=np.diag([1.,np.exp(-1j*theta*sign)])
        np.testing.assert_allclose(gate@encoder,encoder@D,atol=1e-13)
        Ds.append(D)
    good,bad=Ds
    probe=np.array([1,1,0,1],complex)/math.sqrt(3)
    outputs=[np.kron(d,d)@probe for d in Ds]
    assert abs(np.vdot(*outputs))<1e-12
    def projector(state):
        return np.outer(state, state.conj())

    def half_trace_distance(state, target):
        return np.abs(np.linalg.eigvalsh(state - target)).sum() / 2

    weights = (1 - epsilon, epsilon)
    mixture = sum(p * projector(out) for p, out in zip(weights, outputs))
    trace_distance = half_trace_distance(mixture, projector(outputs[0]))
    # The undisclosed sign has a physical partner. Return both registers in
    # the target, so a mere preservation of the material marginal cannot pass.
    sign_and_partner = [np.kron(vec, I[:, j]) for j, vec in enumerate(eig)]
    purified_output = sum(
        math.sqrt(p) * np.kron(out, reference)
        for p, out, reference in zip(weights, outputs, sign_and_partner)
    )
    untouched = sum(math.sqrt(p) * ref for p, ref in zip(weights, sign_and_partner))
    ideal_output = np.kron(outputs[0], untouched)
    joint_distance = half_trace_distance(projector(purified_output), projector(ideal_output))
    np.testing.assert_allclose(joint_distance, math.sqrt(1 - weights[0] ** 2), atol=1e-12)
    bell=np.array([0,1,1,0])/math.sqrt(2)
    dark=np.array([0,1,-1,0])/math.sqrt(2)
    def wrong_arm(d,e):
        return abs(np.vdot(dark,np.kron(d,e)@bell))**2
    assert wrong_arm(good,good)<1e-25 and wrong_arm(bad,bad)<1e-25
    independent=2*epsilon*(1-epsilon)*wrong_arm(good,bad)
    assert abs(independent-9/32)<1e-12
    # Same single-use channel, but two refreshed signs versus one stored sign.
    # Also verify the scalar rival, including its unaltered occupation oscillation.
    chi=theta
    extra=np.diag([1,1,np.exp(-1j*chi),np.exp(-1j*chi)])
    rival=extra@gate
    np.testing.assert_allclose(abs(rival)**2,abs(gate)**2,atol=1e-13)
    def mean_x(excited,bg):
        return (1-excited)*math.cos(theta-bg)+excited*math.cos(-theta-bg)
    return dict(probability_of_wrong_orientation=epsilon,
                unconditional_single_use_half_diamond=epsilon*math.sin(theta),
                tight_two_use_trace_distance=trace_distance,
                purified_joint_trace_distance_on_witness=joint_distance,
                same_source_bell_dark=0.,independent_sources_bell_dark=independent,
                opposite_bias_mean_Ramsey_X_ideal=(mean_x(epsilon,0)+mean_x(1-epsilon,0))/2,
                opposite_bias_mean_Ramsey_X_scalar_rival=(mean_x(epsilon,chi)+mean_x(1-epsilon,chi))/2,
                once_paid_birth_and_return_work_sequence=old["work_inventory"])


def stable(obj):
    if isinstance(obj,dict):
        return {k:stable(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return [stable(x) for x in obj]
    return round(float(obj),10)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    result=stable(calculate())
    wire=(json.dumps(result,indent=2)+"\n").encode()
    path=HERE/"results.json"
    if check:
        if json.loads(path.read_bytes())!=result:
            raise ValueError("1985 phase delivery changed")
    else:
        path.write_bytes(wire)
    print("1985 primary",hashlib.sha256(wire).hexdigest()[:12])
