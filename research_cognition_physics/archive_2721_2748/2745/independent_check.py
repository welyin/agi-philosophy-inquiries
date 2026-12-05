"""Independent invariant-space diagonalisation and two-route alignment certificate."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
d=3
eye=np.eye(d)
omega=np.exp(2j*np.pi/d)
shift=np.roll(eye,1,axis=0)
phase=np.diag(omega**np.arange(d))


def invariant_projector(actions):
    stack=np.vstack([op-np.eye(d*d) for op in actions])
    _, singular, vh=np.linalg.svd(stack, full_matrices=False)
    basis=vh[singular<1e-9].conj().T
    return basis @ basis.conj().T


def common_port(frame):
    return invariant_projector([np.kron(op,frame @ op.conj() @ frame.conj().T)
                                for op in (shift,phase)])


def joint(frame):
    return (np.kron(eye,frame) @ eye.ravel())/np.sqrt(d)


def run():
    first=common_port(eye)
    equal_charge=invariant_projector([np.kron(op,op) for op in (shift,phase)])
    split=invariant_projector([np.kron(shift,eye),np.kron(phase,eye),
                               np.kron(eye,shift.conj()),np.kron(eye,phase.conj())])
    assert np.allclose(first,np.outer(joint(eye),joint(eye).conj()))
    assert np.linalg.norm(equal_charge)+np.linalg.norm(split)<1e-10
    rng=np.random.default_rng(3002745)
    frames=[eye,phase,np.diag(np.exp(1j*np.array([.0,.2,-.2])))]
    for _ in range(12):
        draw=rng.normal(size=(d,d))+1j*rng.normal(size=(d,d))
        frames.append(np.linalg.qr(draw)[0])
    hits=[]
    for frame in frames:
        other=common_port(frame)
        probability=float(np.trace(first @ other).real)
        assert np.isclose(probability,abs(np.trace(frame)/d)**2)
        angle=np.angle(np.trace(frame))
        gap=np.linalg.norm(frame-np.exp(1j*angle)*eye,"fro")**2
        assert np.isclose(gap,2*d*(1-np.sqrt(max(0,probability))),atol=2e-7)
        hits.append(round(float(np.clip(probability,0,1)),9))
    # An unheralded maximally mixed input must not be counted as a calibrated neutral pair.
    blind=float(np.trace(first).real/d**2)
    assert np.isclose(blind,1/9) and np.isclose(hits[0],1) and abs(hits[1])<1e-8
    return {"round":2745,"vacuum_invariant_ranks":{"opposite":int(round(np.trace(first).real)),
            "same":0,"independent_ports":0},"uncorrelated_uniform_acceptance":round(blind,9),
            "both_single_edges_calibrated_two_edge_probabilities":hits[:3],
            "additional_random_frames":len(hits)-3}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    payload=(json.dumps(run(),ensure_ascii=False,indent=2)+"\n").encode()
    path=HERE/"independent_results.json"
    if args.check:
        assert path.read_bytes()==payload
    else:
        path.write_bytes(payload)
    print("2745 independent",hashlib.sha256(payload).hexdigest()[:12])
