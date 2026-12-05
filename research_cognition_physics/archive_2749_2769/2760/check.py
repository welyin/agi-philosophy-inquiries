"""Finite gates for a momentum-resolved emitted quantum and recoiling material."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def half_gate(w, delta, damp, duration):
    return -w*np.expm1((-damp+1j*delta)*duration)/(delta+1j*damp)


def energy(p, mass):
    return np.sqrt(np.dot(p, p)+mass**2)


def run():
    data = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    p = np.array(data["momentum"])
    n = np.array(data["direction"])
    masses = np.array(data["masses"])
    scales = data["scale"]
    initial = np.array([energy(p, m) for m in masses])
    drift = 1-np.dot(n, p)/initial
    rows = []
    mixed_vertex = np.array([[1,.25j,.4],[-.25j,.7,-.1j],[.4,.1j,1.2]])
    equal = masses[:,None] == masses[None,:]
    desired = np.where(equal,mixed_vertex/drift,0)
    for w in data["frequencies"]:
        damp = w*w/scales
        duration = np.log(scales/w) / damp
        cutoff = np.exp(-damp*duration)
        final = np.array([energy(p-w*n,m) for m in masses])
        detuning = w + final[:,None] - initial[None,:]
        factor = half_gate(w,detuning,damp,duration)
        errs = np.abs(factor-np.where(equal,1/drift,0))
        bounds = np.empty_like(errs)
        for b in range(len(masses)):
            for a in range(len(masses)):
                if equal[b,a]:
                    bounds[b,a] = (w/(2*masses[a])+damp/w)/drift[a]**2+cutoff/drift[a]
                else:
                    gap = abs(initial[b]-initial[a])
                    assert 2*w<gap
                    bounds[b,a] = w*(1+cutoff)/(gap-2*w)
        assert np.all(errs<=bounds+1e-12)
        actual = factor*mixed_vertex
        assert np.linalg.norm(actual-desired)<=np.max(bounds)*np.linalg.norm(mixed_vertex)
        rows.append({"omega":w,"duration":round(float(duration),6),
                     "largest_same_mass_error":round(float(errs[equal].max()),8),
                     "largest_different_mass_residue":round(float(errs[~equal].max()),8),
                     "matrix_error":round(float(np.linalg.norm(actual-desired)),8)})
    ma = data["resonant_mother"]
    mb = np.sqrt(data["resonant_daughter_squared"])
    w = (ma**2-mb**2)/(2*ma)
    gamma = data["resonance_gamma"]
    T = data["resonance_window"]
    delta = w+np.hypot(mb,w)-ma
    peak = abs(half_gate(w,delta,gamma,T))
    assert abs(delta)<1e-12 and peak>20
    assert rows[-1]["matrix_error"]<rows[0]["matrix_error"]
    return {"round":2760,"gate_data":rows,"recoil_resonance_frequency":round(float(w),8),
            "normalized_unequal_mass_peak":round(float(peak),8)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload=(json.dumps(run(),indent=2)+"\n").encode()
    target=HERE/"results.json"
    if args.check:
        assert target.read_bytes()==payload
    else:
        target.write_bytes(payload)
    print("2760 main",hashlib.sha256(payload).hexdigest()[:12])
