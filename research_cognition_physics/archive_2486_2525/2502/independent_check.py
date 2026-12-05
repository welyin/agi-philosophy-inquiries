"""Two physical seven-leaf receivers. Audit two-time partial-swap parity."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def block_swap(da, db, which):
    ident = np.eye((da*db)**2).reshape(da, db, da, db, -1)
    return ident.swapaxes(which, which+2).reshape((da*db)**2, -1)


def magnetic_meter():
    # C couples (spin 1, spin 1/2) to spin 1/2; the two columns fix its phase.
    c = np.zeros((6, 2))
    c[[1,2],0] = [math.sqrt(2/3), -math.sqrt(1/3)]
    c[[3,4],1] = [math.sqrt(1/3), -math.sqrt(2/3)]
    cc = np.kron(c,c)
    s = block_swap(2,1,0)
    p0, p1 = (np.eye(4)-s)/2, (np.eye(4)+s)/2
    out = []
    for part, sign in ((0,-1),(1,1)):
        compressed = cc.T @ block_swap(3,2,part) @ cc
        np.testing.assert_allclose(compressed,sign*p0/3+5*p1/9,atol=2e-15)
        flag = sign*p0+3*p1/5
        np.testing.assert_allclose(flag@compressed,np.eye(4)/3,atol=2e-15)
        # A positive flag dilation for the absolute attenuation of each sector.
        np.testing.assert_allclose(flag.T@flag + (4*p1/5).T@(4*p1/5),np.eye(4),atol=2e-15)
        out.append(np.round(np.linalg.eigvalsh(compressed),10).tolist())
    return out


def two_time(da, db, pairs, part):
    sw = block_swap(da,db,part)
    n2 = sw.shape[0]
    projectors = [(np.eye(n2)+s*sw)/2 for s in (1,-1)]
    out = np.zeros((2,2))
    for a, b, weight in pairs:
        channel = np.kron(a,b)
        for i, pi in enumerate(projectors):
            for j, pj in enumerate(projectors):
                out[i,j] += weight*np.linalg.norm(pj@channel@pi,"fro")**2/n2
    return out


def test():
    coeff = np.array([[-.5,5/6],[-.5,5/6],[1,1/3]])
    k = np.diag(coeff.ravel())
    schmidt = np.linalg.svd(coeff,compute_uv=False)**2
    schmidt /= schmidt.sum()
    ps = np.trace(k.T@k)/6
    rows = []
    for part in (0,1):
        table = two_time(3,2,[(k,k,1)],part)
        assert np.isclose(table.sum(),ps**2)
        mismatch = table[0,1]+table[1,0]
        assert np.isclose(mismatch/table.sum(),(1-schmidt@schmidt)/2)
        rows.append({"site": ["A","B"][part], "conditional_mismatch":round(mismatch/table.sum(),12),
                     "incident_pair_mismatch_probability_with_meters":round(mismatch/25,12),
                     "incident_pair_both_codes_and_meters_probability":round(table.sum()/25,12)})
    # Common/different branch phases on a real local B swap with eigenvalues +1,-1.
    bphase = np.kron(np.eye(3),np.diag([1.,-1.]))
    ident = np.eye(6)
    shared = [(ident,ident,.5),(bphase,bphase,.5)]
    independent = [(a,b,.25) for a in (ident,bphase) for b in (ident,bphase)]
    audit = {}
    for label, pairs in (("shared_history",shared),("independent_resets",independent)):
        audit[label] = []
        for side in (0,1):
            table = two_time(3,2,pairs,side)
            audit[label].append(round(table[0,1]+table[1,0],12))
    assert audit == {"shared_history":[0.,0.],"independent_resets":[0.,0.25]}
    return {
        "magnetic_exchange_after_two_local_seven_leaf_projections_A_B":magnetic_meter(),
        "accepted_parity_meter_state_independent_rate":0.2,
        "return_on_uniform_six_code_one_shot":round(ps,12),
        "normalized_operator_schmidt_weights":np.round(schmidt,12).tolist(),
        "two_time_after_full_cross_leaf_swap":rows, "local_b_dephasing_test":audit,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    options = parser.parse_args()
    report = json.dumps(test(),sort_keys=True,indent=2)+"\n"
    path = Path(__file__).with_name("independent_results.json")
    if options.check:
        if path.read_text(encoding="utf-8") != report:
            raise SystemExit("2502 independent results differ")
    else:
        with path.open("w",encoding="utf-8",newline="\n") as handle:
            handle.write(report)
    print("2502 independent",hashlib.sha256(report.encode("utf-8")).hexdigest()[:12])
