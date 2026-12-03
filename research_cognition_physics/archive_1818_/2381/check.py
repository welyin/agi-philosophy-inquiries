"""Construct all four actual preparations and compare unconditioned detector tables."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def full_source():
    # In the successful window two spin-two symmetric blocks form a singlet.
    symmetric = np.zeros((5,16))
    for bitstring in range(16):
        k = bitstring.bit_count()
        symmetric[k,bitstring] = 1/math.sqrt(math.comb(4,k))
    pair = sum((-1)**k*np.outer(symmetric[k],symmetric[4-k]) for k in range(5))/math.sqrt(5)
    blank = np.array([0,1,-1,0])/math.sqrt(2)
    state = np.kron(pair.ravel(),blank)
    assert np.isclose(state@state,1)
    return state.reshape([2]*10)


def reduced(state, kept):
    residual = [i for i in range(state.ndim) if i not in kept]
    vectors = state.transpose(*kept,*residual).reshape(4,-1)
    return vectors@vectors.T


def compute():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    old = json.loads((HERE/cfg["ancestor"]).read_bytes())
    assert np.isclose(old["exact_gate_and_directed_mixture"][0]["blank_probability"],2/3)
    state = full_source()
    rhos = {k:reduced(state,keep) for k,keep in cfg["labels"].items()}
    rho_plus, rho_minus = rhos["sisters"],rhos["returned_blank"]
    assert np.allclose(rhos["cross"], (3*rho_plus+5*rho_minus)/8)
    assert np.allclose(rhos["fresh_and_sister"], (3*rho_plus+rho_minus)/4)
    swap = np.eye(4).reshape(2,2,2,2).transpose(1,0,2,3).reshape(4,4)
    spin_dot = 2*swap-np.eye(4)
    cvals = {k:float(np.trace(rho@spin_dot)) for k,rho in rhos.items()}

    # Same lossy anisotropic binary apparatus, with a recorded fail outcome.
    effects = [0.15*np.diag([0,1,2,3]), .35*rho_minus]
    effects.append(np.eye(4)-sum(effects))
    assert all(np.linalg.eigvalsh(e)[0]>=-1e-12 for e in effects)
    records = {k:np.array([np.trace(rho@e) for e in effects]) for k,rho in rhos.items()}
    assert np.allclose(records["cross"], (3*records["sisters"]+5*records["returned_blank"])/8)
    # Throwing away failures changes the mixing weights.
    normalized = {k:r[:2]/sum(r[:2]) for k,r in records.items()}
    exposure_error = np.max(np.abs(normalized["cross"]-
                         (3*normalized["sisters"]+5*normalized["returned_blank"])/8))
    assert exposure_error>0.05
    strength = math.prod(cfg["spin_analyzers"])*math.prod(cfg["transfer_survival"])
    angular = {}
    for k,c in cvals.items():
        d = c*strength/3
        # Isotropic pair: density of relative cosine is (1+d*x)/2.
        mean = d/3
        forward = .5+d/4
        x,w = np.polynomial.legendre.leggauss(5)
        assert np.isclose(w @ (x*(1+d*x)/2),mean)
        xp = (x+1)/2
        assert np.isclose(w @ (1+d*xp)/4,forward)
        angular[k] = {"mean_cosine":round(mean,10),"same_hemisphere_probability":round(forward,10)}
    return {"singlet_weights":{k:round((1-v)/4,10) for k,v in cvals.items()},
            "raw_three_outcome_example":{k:np.round(r,10).tolist() for k,r in records.items()},
            "error_if_failures_discarded_before_mixing":round(float(exposure_error),10),
            "conditional_weak_holdouts_at_benchmark_inputs":angular}


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--check",action="store_true")
    cfg = arg.parse_args()
    raw = (json.dumps(compute(),indent=2)+"\n").encode()
    path = HERE/"results.json"
    if path.exists() or cfg.check:
        if path.read_bytes()!=raw:
            raise ValueError("Frozen results differ")
    else:
        with path.open("xb") as f:
            f.write(raw)
    print("2381",hashlib.sha256(raw).hexdigest()[:12])
