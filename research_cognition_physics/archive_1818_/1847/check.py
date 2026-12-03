"""Finite-weight calorimetry of joins in the recorded pair from round 1845."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())
OUT = HERE / "results.json"
PERMS = list(itertools.permutations(range(3)))
H = np.array([0, 1, 1, 2])


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=3e-10)


def tidy(x):
    return np.round(np.asarray(x), 10).tolist()


def parity(p):
    return sum(p[i] > p[j] for i in range(3) for j in range(i+1,3)) % 2


def energy_gate(levels):
    shape = (4,4,levels)
    gate = np.zeros((16*levels,16*levels), dtype=int)
    energy = np.zeros(16*levels, dtype=int)
    for e, r, n in np.ndindex(shape):
        k = np.ravel_multi_index((e,r,n),shape)
        shifted = n + H[r] - H[e]
        final = (r,e,shifted) if 0 <= shifted < levels else (e,r,n)
        gate[np.ravel_multi_index(final,shape),k] = 1
        energy[k] = H[r]+n
    close(gate@ gate, np.eye(len(gate)))
    close(gate, gate.T)
    close(gate*energy, energy[:,None]*gate)
    return gate


def compare(joint, p, bath, gate):
    levels, ready = CFG["weight_levels"], CFG["weight_ready_level"]
    # Output bins are actual pointer, bath and weight; both bath energy readings survive.
    dist = np.zeros(5)
    okheat = 0.
    ok = 0.
    errors = np.zeros(4)
    margin = np.zeros(4)
    for i,j in np.ndindex(3,3):
        e = (j-p[i])%3
        errors[e] += joint[i,j]
        for old, thermal in enumerate(bath):
            q = joint[i,j]*thermal
            src = np.ravel_multi_index((e,old,ready),(4,4,levels))
            pointer, new, n = np.unravel_index(int(np.argmax(gate[:,src])),(4,4,levels))
            heat = H[new]-H[old]
            close(heat, ready-n)
            close([pointer,new],[old,e])
            dist[2+heat] += q
            margin[pointer] += q
            if pointer == 0:
                ok += q
                okheat += q*heat
    close(margin,bath)
    close(ok,bath[0])
    close(okheat/ok, 1-errors[0])
    mean = dist@np.arange(-2,3)
    close(mean, .5-errors[0])
    return mean,dist


def invert(joint, means):
    chosen = [tuple(v) for v in CFG["readout_permutations"]]
    matches = {p:.5-means[p] for p in chosen}
    for sign in (0,1):
        group = [p for p in PERMS if parity(p)==sign]
        missing, = set(group)-matches.keys()
        matches[missing] = 1-sum(matches[p] for p in group if p in matches)
        close(matches[missing],.5-means[missing])
    rows,cols = joint.sum(axis=1), joint.sum(axis=0)
    result = np.empty((3,3))
    for i,j in np.ndindex(3,3):
        result[i,j] = (sum(matches[p] for p in PERMS if p[i]==j)+rows[i]+cols[j]-1)/3
    close(result,joint)
    return result


def witness_partner():
    # The redundant trit can contain coherences entangled with an arbitrary partner.
    vec = np.array([[1,2j],[.4j,-2],[-.3,.8+1j]],complex)
    vec /= np.linalg.norm(vec)
    inp = np.zeros((3,3,2),complex)
    out = np.zeros_like(inp)
    for i in range(3):
        inp[i,i,:] = vec[i,:]
    for i,j in np.ndindex(3,3):
        out[i,(j-i)%3,:] = inp[i,j,:]
    close(out[:,0,:],vec)
    close(out[:,1:,:],0)


def run():
    old = runpy.run_path(str(HERE/CFG["capture_program"]))
    source = old["records_from_original_pair"]()
    frozen = json.loads((HERE/CFG["capture_result"]).read_bytes())["rows"]
    p = json.loads((HERE/CFG["calibrated_bath"]).read_bytes())["thermal_test"]["old_excitation"]
    close(p,.25)
    bath = np.kron([1-p,p],[1-p,p])
    gate = energy_gate(CFG["weight_levels"])
    witness_partner()
    design = np.array([np.eye(3)[list(v)].ravel() for v in PERMS])
    rc = np.array([np.outer(np.eye(3)[i],np.ones(3)).ravel() for i in range(3)]
                  + [np.outer(np.ones(3),np.eye(3)[j]).ravel() for j in range(3)])
    chosen = [PERMS.index(tuple(v)) for v in CFG["readout_permutations"]]
    assert np.linalg.matrix_rank(rc) == 5
    assert np.linalg.matrix_rank(np.vstack([rc,design[chosen]])) == 9
    def protocol(joint):
        reads = {k:compare(joint,k,bath,gate) for k in PERMS}
        means = {k:v[0] for k,v in reads.items()}
        invert(joint,means)
        return {"mean_heat_Delta_in_permutation_order":tidy([means[k] for k in PERMS]),
                "identity_heat_P_minus2_to_plus2":tidy(reads[(0,1,2)][1])}
    examples = {}
    for lam,joint in source.items():
        close(joint,frozen[str(lam)]["boundary_four_six_by_both_no_record_x_y"])
        for label, q in zip(["all","four","six"],[joint.sum(axis=0),*joint]):
            m = q/q.sum()
            examples[f"lambda{lam}_{label}"] = {
                "sector_probability":tidy(q.sum()),"marginal":tidy(m),
                "same":protocol(np.diag(m)), "two_independent_captures":protocol(np.outer(m,m))}
    base = source[0].sum(axis=0)
    circulation = CFG["circulation_competitor_amplitude"] * np.array([[0,1,-1],[-1,0,1],[1,-1,0]])
    competitors = []
    for s in (1,-1):
        joint = np.outer(base,base)+s*circulation
        assert joint.min()>0
        close(joint.sum(axis=1),base)
        close(joint.sum(axis=0),base)
        competitors.append(protocol(joint))
    q0,q1 = [np.array(v["mean_heat_Delta_in_permutation_order"]) for v in competitors]
    close(q0[0],q1[0])
    close(np.max(np.abs(q0-q1)),.12)
    return {"units":"original bath gap Delta", "bath_Gibbs_populations":tidy(bath),
            "pure_zero_herald_probability":tidy(bath[0]),"permutations":PERMS,
            "old_capture_cases":examples, "circulation_competitors":competitors}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = json.loads(json.dumps(run()))
    if args.check:
        if json.loads(OUT.read_bytes()) != result:
            raise SystemExit("1847 result mismatch")
    else:
        with OUT.open("x",encoding="utf8",newline="\n") as stream:
            stream.write(json.dumps(result,indent=2)+"\n")
    print("1847 PASS",hashlib.sha256(OUT.read_bytes()).hexdigest()[:12])
