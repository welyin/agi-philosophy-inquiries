"""Reconstruct a binary decay tree and its attainable event-shape endpoint."""
import argparse
import hashlib
import json
from math import cos, pi, sin, sqrt
from pathlib import Path

import numpy as np


def cascade(beta, angles):
    """Rest-frame decay rays boosted into the ancestor frame, in units E=c=1."""
    packets = []
    for direction, (u, azimuth) in zip((1,-1),angles):
        radial = sqrt(1-u*u)
        for sign in (-1,1):
            energy = (1+direction*beta*sign*u)/4
            transverse = sign*sqrt(1-beta*beta)*radial/4
            p = [transverse*cos(azimuth),transverse*sin(azimuth),(sign*u+direction*beta)/4]
            packets.append([energy]+p)
    return np.array(packets)


def shape(packets):
    energy = packets[:,0]
    directions = packets[:,1:]/energy[:,None]
    second = (directions.T*energy) @ directions
    eigen = np.linalg.eigvalsh(second)
    assert np.allclose(np.linalg.norm(directions,axis=1),1)
    assert np.allclose(packets.sum(axis=0),[1,0,0,0])
    return directions, eigen, 1.5*(1-np.dot(eigen,eigen))


def compute():
    here = Path(__file__).parent
    inputs = json.loads((here/"inputs.json").read_text(encoding="utf-8"))
    receipt = json.loads((here.parent/"2421"/"results.json").read_text(encoding="utf-8"))
    assert receipt["trained_and_direct_receipts"]["1"]["both_one"] == 336
    ideal = cascade(1/sqrt(3),[(0,0),(0,pi/2)])
    rays, spectrum, cshape = shape(ideal)
    gram = rays @ rays.T
    assert np.allclose(gram,np.eye(4)*4/3-np.ones((4,4))/3)
    assert np.allclose(spectrum,1/3) and np.isclose(cshape,1)
    for j in (1,2,3):
        pair = ideal[0]+ideal[j]
        assert np.isclose(pair[0]**2 - sum(pair[1:]**2),1/6)
    mass_ratio = inputs["pion_MeV"]/inputs["kaon_MeV"]
    beta2 = 1-4*mass_ratio**2
    endpoint = 1-2.25*(beta2-1/3)**2
    best = 0
    count = 0
    for first in (-1,-.8,-.4,0,.3,.75,1):
        for second in (-1,-.6,-.1,0,.5,1):
            for phi in (0,pi/5,pi/3,pi/2,2.3):
                _, eigen, value = shape(cascade(sqrt(beta2),[(first,0),(second,phi)]))
                assert eigen[-1] >= beta2-2e-14 and value <= endpoint+2e-14
                best = max(best,value)
                count += 1
    assert abs(best-endpoint) < 2e-14
    return {"round":2427,"isotropic_packet_weights":"1/4","off_diagonal_cos":"-1/3",
            "speed_over_c":"1/sqrt(3)","intermediate_mass_over_parent":"1/sqrt(6)",
            "kaon_beta_squared":round(beta2,12),
            "kaon_min_operator_distance_from_I_over_3":round(beta2-1/3,12),
            "kaon_max_C_per_on_shell_event":round(endpoint,12),
            "cascades_numerically_checked":count,
            "conditional_intermediate_mass_MeV_at_kaon_energy":round(inputs["kaon_MeV"]/sqrt(6),8)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    path=Path(__file__).with_name("results.json")
    payload=(json.dumps(compute(),ensure_ascii=False,indent=2)+"\n").encode()
    if args.check or path.exists():
        assert path.read_bytes()==payload
    else:
        path.write_bytes(payload)
    print("2427 main",hashlib.sha256(payload).hexdigest()[:12])


if __name__=="__main__":
    main()
