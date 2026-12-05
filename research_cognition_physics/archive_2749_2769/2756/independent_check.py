"""Independent CM construction, rank test, and delayed reversed-source reserve."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


def boost_from_cm(four, v):
    v2 = np.dot(v, v)
    gamma = 1/np.sqrt(1-v2)
    q = np.dot(v, four[1:])
    return np.r_[gamma*(four[0]+q),
                 four[1:] + ((gamma-1)*q/v2+gamma*four[0])*v]


def recoil_set(beam, target, directions):
    v = beam[1:]/(beam[0]+target)
    gamma = 1 / np.sqrt(1-np.dot(v,v))
    cm_mag = gamma*target*np.linalg.norm(v)
    quiet = np.r_[target,0.,0.,0.]
    result = []
    for d in directions:
        scattered = boost_from_cm(np.r_[gamma*target,cm_mag*d],v)
        q = scattered-quiet
        rem = beam-q
        assert np.isclose(scattered[0]**2-scattered[1:]@scattered[1:],target**2)
        assert np.isclose(rem[0]**2-rem[1:]@rem[1:],beam[0]**2-beam[1:]@beam[1:])
        result.append(q)
    return np.array(result)


def run():
    beam=np.array([5.,1.8,2.4,0.])
    direction=beam[1:]/3
    null=np.r_[1.5,1.5*direction]
    rng=np.random.default_rng(2756)
    directions=rng.normal(size=(32,3))
    directions/=np.linalg.norm(directions,axis=1)[:,None]
    q1 = recoil_set(beam,2.,directions)
    q2 = recoil_set(beam,4.,directions)
    spoof = recoil_set(null,2.,directions)
    assert np.allclose(spoof,q1)
    assert not np.allclose(recoil_set(null,4.,directions),q2)
    metric=np.array([1.,-1.,-1.,-1.])
    full=np.vstack((q1[:8],q2[:8]))
    lhs=full*metric
    rhs=(full*lhs).sum(axis=1)/2
    recovered=np.linalg.lstsq(lhs,rhs,rcond=None)[0]
    assert np.linalg.matrix_rank(q1*metric)==3 and np.linalg.matrix_rank(lhs)==4
    assert np.allclose(recovered,beam)
    delta=q2[-1]
    size=np.linalg.norm(delta[1:])
    gain=delta[0]
    single=(size+gain)/2
    optimal_moving=single*delta[1:]/size
    assert np.isclose(np.linalg.norm(optimal_moving-delta[1:]),single-gain)
    paired=size+gain
    for r in rng.normal(size=(100,3)):
        required=max(np.linalg.norm(r),
                     gain+np.linalg.norm(r-delta[1:]),gain+np.linalg.norm(r+delta[1:]))
        assert required>=paired-1e-12
    assert np.isclose(max(0.,gain+np.linalg.norm(delta[1:]),gain+np.linalg.norm(-delta[1:])),paired)
    return {"rank_one_target":3,"rank_two_targets":4,
            "matched_at_one_target_beam_masses":[4.0,0.0],
            "recovered_four_momentum":np.round(recovered,8).tolist(),
            "held_out_residual":round(float(abs((delta*metric)@recovered-(delta*metric)@delta/2)),8),
            "known_single_kick_stock":round(float(single),8),
            "common_stock_opposite_kicks":round(float(paired),8)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    payload=(json.dumps(run(),indent=2)+"\n").encode()
    out=HERE/"independent_results.json"
    if args.check:
        assert out.read_bytes()==payload
    else:
        out.write_bytes(payload)
    print("2756 independent", hashlib.sha256(payload).hexdigest()[:12])
