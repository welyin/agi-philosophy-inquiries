"""Check the common pair symmetry, its coherent branch test and the finite-data certificate."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def pair_purity(f):
    density = f @ f.conj().T
    return np.trace(density @ density).real


def covariance_error(u, f, v):
    return np.linalg.norm(u @ f @ v.T - f)


def random_unitary(rng, d):
    matrix = rng.normal(size=(d,d))+1j*rng.normal(size=(d,d))
    q, _ = np.linalg.qr(matrix)
    return q


def run():
    config=json.loads((Path(__file__).with_name("inputs.json")).read_text(encoding="utf8"))
    d=config["colour_dimension_example"]
    clock=np.diag(np.exp(2j*np.pi*np.arange(d)/d))
    shift=np.roll(np.eye(d),1,axis=0)
    f=np.eye(d)/math.sqrt(d)
    g=clock/math.sqrt(d)
    # Both sorted pair density matrices pass each separate conjugation test on each branch.
    for control in (clock,shift):
        for h in (f,g):
            moved=control@h@control.conj().T
            assert np.isclose(abs(np.vdot(h,moved)), 1)
    returned=np.array([np.vdot(h,shift@h@shift.conj().T) for h in (f,g)])
    p_fringe=abs(np.mean(returned))**2
    assert np.isclose(p_fringe, .25)
    assert abs(np.vdot(f,g))<1e-12 and np.isclose(pair_purity(g),1/d)
    not_flat=np.diag(np.sqrt([1/2,1/3,1/6]))
    assert np.isclose(np.vdot(not_flat,not_flat),1) and pair_purity(not_flat)>1/d
    rng=np.random.default_rng(1923)
    for _ in range(20):
        w=random_unitary(rng,d)
        u=random_unitary(rng,d)
        f0=w/math.sqrt(d)
        v=(w.conj().T@u.conj().T@w).T
        assert covariance_error(u,f0,v)<1e-12
        noisy=f0+.012*(rng.normal(size=(d,d))+1j*rng.normal(size=(d,d)))
        noisy/=np.linalg.norm(noisy)
        second=noisy+.01*(rng.normal(size=(d,d))+1j*rng.normal(size=(d,d)))
        second/=np.linalg.norm(second)
        left,_,vh=np.linalg.svd(noisy)
        polar=left@vh
        v=(polar.conj().T@u.conj().T@polar).T
        eps=max(0,pair_purity(noisy)-1/d)
        delta=max(0,1-abs(np.vdot(noisy,second)))
        assert covariance_error(u,noisy,v) <= 2*math.sqrt(d*eps)+1e-12
        assert covariance_error(u,second,v) <= 2*(math.sqrt(d*eps)+math.sqrt(2*delta))+1e-12
    e=config["near_test"]["purity_excess"]
    h=config["near_test"]["visibility_deficit"]
    return {"same_individual_purities":[round(pair_purity(t),10) for t in (f,g)],
            "aligned_and_twisted_cross_visibility":[1,round(float(abs(np.vdot(f,g))),10)],
            "twisted_cyclic_pulse_neutral_return":round(float(p_fringe),10),
            "aligned_but_nonflat_purity":round(float(pair_purity(not_flat)),10),
            "pair_channel_isometry_error_bound":round(2*(math.sqrt(d*e)+math.sqrt(2*h)),10),
            "connected_group_real_dimensions_aligned_twisted": [d*d,d]}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    wire=json.dumps(run(),indent=2)+"\n"
    path=Path(__file__).with_name("results.json")
    if parser.parse_args().check:
        assert json.loads(path.read_text(encoding="utf8"))==json.loads(wire)
    else:
        path.write_text(wire,encoding="utf8")
    print("1923 main",hashlib.sha256(wire.encode()).hexdigest()[:12])
