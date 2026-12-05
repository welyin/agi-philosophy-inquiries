"""Check the two-branch angular information bound and the event-wise shape endpoint."""
import argparse
import hashlib
import json
from math import asin, cos, log2, pi, sqrt
from pathlib import Path

import numpy as np
from check import cascade, shape


def kl(p, q):
    values = [(p,q),(1-p,1-q)]
    return sum(a*log2(a/b) for a,b in values if a)


def compute():
    epsilon = 1/30
    q = 2*asin(3*epsilon)/pi
    # A uniform finite phase lattice gives a separately normalized two-density witness.
    a = np.arange(360)*pi/360
    passed = np.abs(np.cos(a[:,None]-a[None,:])) <= 3*epsilon
    q_grid = passed.mean()
    p = .90
    density = np.where(passed,p/q_grid,(1-p)/(1-q_grid))
    assert np.allclose(density.mean(axis=0),1) and np.allclose(density.mean(axis=1),1)
    assert abs((density[passed].sum()/density.size)-p) < 1e-12
    assert abs(np.mean(density*np.log2(density))-kl(p,q_grid)) < 1e-12
    for phi in a[::9]:
        _, eig, measured = shape(cascade(1/sqrt(3),[(0,0),(0,phi)]))
        assert np.isclose(max(abs(eig-1/3)),abs(cos(phi))/3)
        assert np.isclose(measured,1-cos(phi)**2/3)
    for beta in (0,.15,.35,1/sqrt(3),.77,.94):
        bound = 1-2.25*(beta**2-1/3)**2
        for u in (-1,-.3,0,.51,.87):
            for v in (-1,0,.27,1):
                _,_,value=shape(cascade(beta,[(u,0),(v,.4)]))
                assert value<=bound+2e-14
        assert np.isclose(shape(cascade(beta,[(0,0),(0,pi/2)]))[2],bound)
    return {"epsilon":"1/30","independent_pass_rate":round(q,12),
            "mutual_bits_at_90_percent":round(kl(p,q),12),
            "mutual_bits_at_100_percent":round(-log2(q),12),
            "independent_mean_C":"5/6","coordinated_mean_C":"1",
            "finite_phase_lattice":360,"validated_speeds":6}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    path=Path(__file__).with_name("angle_results.json")
    payload=(json.dumps(compute(),ensure_ascii=False,indent=2)+"\n").encode()
    if args.check or path.exists():
        assert path.read_bytes()==payload
    else:
        path.write_bytes(payload)
    print("2427 angular supplement",hashlib.sha256(payload).hexdigest()[:12])


if __name__=="__main__":
    main()
