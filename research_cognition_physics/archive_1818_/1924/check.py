"""Keep all four actual charged flavours; test their old connector on a fifth particle."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def rounded(x):
    return round(float(x),10) + 0.0


def readers():
    eps = np.zeros((3,3,3))
    for k,i,j in itertools.permutations(range(3)):
        order = [k,i,j]
        sign = (-1)**sum(a>b for n,a in enumerate(order) for b in order[n+1:])
        eps[k,i,j] = sign / math.sqrt(6)
    # The third material enters the actual rank-one three-slot detector.
    wedge = math.sqrt(3) * eps.reshape(3,9).T
    swap = np.eye(9).reshape(3,3,9).transpose(1,0,2).reshape(9,9)
    minus = (np.eye(9)-swap)/2
    assert np.allclose(wedge @ wedge.T,minus)
    return eps,wedge,minus


def binned(amplitude,eps,minus):
    # Two positive colours index rows, their two actual conjugates index columns.
    bins, mixed_clicks = [],[]
    for positive in (np.eye(9)-minus,minus):
        post = positive @ amplitude
        counts = [np.linalg.norm(post@p.T)**2 for p in (np.eye(9)-minus,minus)]
        contractions = post @ eps.reshape(3,9).T
        click = np.linalg.norm(contractions)**2/3
        assert np.isclose(9*click,counts[1])
        assert np.isclose(np.linalg.norm(post)**2-9*click,counts[0])
        bins.append(counts)
        mixed_clicks.append(click)
    return np.array(bins),np.array(mixed_clicks)


def inspect(left,right,eps,wedge,minus):
    matrix=np.kron(left,right)/3
    counts, clicks = binned(matrix,eps,minus)
    signs=np.array([1,-1])
    cross=float(signs @ counts @ signs)
    accept=minus @ matrix @ eps.reshape(3,9).T
    gram=accept.conj().T @ accept
    eigen=np.linalg.eigvalsh(gram)
    k=left.conj().T@right
    z=np.linalg.eigvals(k)
    expected=np.sort([abs(a+b)**2/108 for a,b in itertools.combinations(z,2)])
    assert np.allclose(eigen,expected)
    assert np.isclose(cross,abs(np.trace(k))**2/9)
    floor=(3*math.sqrt(max(0,cross))-1)**2/108
    assert floor <= eigen[0]+1e-9
    assert np.isclose(eigen.mean(),(1+3*cross)/108)
    assert np.isclose(eigen.mean(),clicks[1])
    choi=float(abs(np.trace(wedge.T @ accept))**2/(3*np.trace(gram).real))
    return {"full_pair_swap":rounded(cross),"joint_positive_negative_parities":counts.round(10).tolist(),
            "mixed_probe_clicks_when_positive_plus_or_minus":list(map(rounded,clicks)),
            "unknown_input_success_eigenvalues":list(map(rounded,eigen)),
            "physical_mixed_input_mean":rounded(eigen.mean()),
            "fixed_old_wedge_Choi_pass_given_load":rounded(choi)}


def calculate():
    cfg=read(HERE/"inputs.json")
    old=read(HERE/cfg["old_material"])
    assert tuple(old["charges_in_thirds"][x] for x in ("a","b","c","f"))==(2,-1,1,2)
    eps,wedge,minus=readers()
    cases=[inspect(np.eye(3),np.diag(np.exp(1j*np.radians(angles))),eps,wedge,minus)
           for angles in cfg["phase_examples_degrees"]]
    # Sharp lower envelope for every real trace modulus, including below one.
    for r in cfg["sharpness_samples_trace_modulus"]:
        angle=math.acos((r-1)/2)
        k=np.diag([1,np.exp(1j*angle),np.exp(-1j*angle)])
        result=inspect(np.eye(3),k,eps,wedge,minus)
        assert abs(result["unknown_input_success_eigenvalues"][0]-(r-1)**2/108)<1e-9
    rng=np.random.default_rng(1924)
    for _ in range(6):
        raw=rng.normal(size=(9,9))+1j*rng.normal(size=(9,9))
        binned(raw/np.linalg.norm(raw),eps,minus)
        pair=[np.linalg.qr(rng.normal(size=(3,3))+1j*rng.normal(size=(3,3)))[0] for _ in range(2)]
        inspect(*pair,eps,wedge,minus)
    clock=np.diag(np.exp(2j*math.pi*np.arange(3)/3))
    tags=[inspect(u,u,eps,wedge,minus) for u in (np.linalg.matrix_power(clock,k) for k in range(3))]
    assert all(row["full_pair_swap"]==1.0 for row in tags)
    assert np.isclose([row["fixed_old_wedge_Choi_pass_given_load"] for row in tags],[1,0,0]).all()
    return {"example_diagonal_receipts":cases,"sharpness_and_general_detector_identity_verified":True,
            "shared_unlogged_frame_given_success_Choi_pass":rounded(np.mean([row["fixed_old_wedge_Choi_pass_given_load"] for row in tags])),
            "common_tag_success_in_every_trial_class":rounded(1/27)}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    wire=json.dumps(result,indent=2)+"\n"
    path=HERE/"results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf8"))==result
    else:
        path.write_text(wire,encoding="utf8")
    print("1924 main",hashlib.sha256(wire.encode()).hexdigest()[:12])
