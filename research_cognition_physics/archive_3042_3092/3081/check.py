"""Autonomous diamond: partner-safe common arrival and closed longitudinal recoil."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def diamond(cosine):
    theta=math.acos(cosine)
    a=np.array([[1,0,0],[0,0,1],[0,1,0]],complex)
    d=np.diag(np.exp(1j*np.array([0,theta,-theta])))
    b=d@a
    h=np.zeros((12,12),complex)
    for left,right,gate in ((0,1,a),(1,3,b),(0,2,b),(2,3,a)):
        h[3*right:3*right+3,3*left:3*left+3]=gate
    return h+h.conj().T


def run(cfg):
    h=diamond(cfg["cos_theta"])
    energy,basis=np.linalg.eigh(h)
    t=5*math.pi/2
    def evolution(time):
        return (basis*np.exp(-1j*time*energy))@basis.conj().T
    full=evolution(t)
    assert np.max(abs(full[9:12,:3]+np.eye(3))) < 1e-12
    assert np.linalg.norm(full[:9,:3])<1e-12
    entangled=np.eye(3)/math.sqrt(3)
    assert abs(np.trace(entangled.conj().T@full[9:12,:3]@entangled)+1)<1e-12
    rows=[]
    for time in (t/5,t/2,t):
        states=evolution(time)[:,:3].reshape(4,3,3)
        probs=(abs(states)**2).sum(axis=1)
        spans=np.array([0,1,1,2])@probs
        ratio=cfg["masses"]["packet"]/sum(cfg["masses"].values())
        rows.append({"time":time,"right_port":probs[-1].tolist(),
                     "support_displacements":[float(x) for x in -ratio*spans]})
    jitter=cfg["timing_error_in_hbar_over_J"]
    block=evolution(t+jitter)[9:12,:3]
    floor=float(np.linalg.eigvalsh(-((block+block.conj().T)/2)).min()**2)
    assert floor>=(1-jitter*jitter)**2-1e-13
    clock_argument=t*cfg["internal_clock_gap_over_J"]
    return {"common_arrival_time":t,"right_block":"minus identity (3)",
            "intermediate_and_final":rows,
            "partner_target_fidelity_at_jitter":floor,
            "uniform_window_fidelity_lower_bound":(1-jitter*jitter)**2,
            "two_state_clock_tick_probability":math.sin(clock_argument/2)**2}

def verify(new, saved):
    if isinstance(new, dict):
        assert new.keys() == saved.keys()
        for key in new:
            verify(new[key], saved[key])
    elif isinstance(new, list):
        assert len(new) == len(saved)
        for x, y in zip(new, saved):
            verify(x, y)
    elif isinstance(new, float):
        assert math.isclose(new, saved, rel_tol=1e-9, abs_tol=1e-60), (new, saved)
    else:
        assert new == saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run(json.loads((HERE/"inputs.json").read_bytes()))
    if args.check:
        verify(result, json.loads((HERE/"results.json").read_bytes()))
        print(HERE.name, "checks passed")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
