"""Verify source-indistinguishability, echo readout, and the nonreciprocal ambiguity."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def mode_read(pplus,pminus,pempty,r):
    return math.sqrt(max(0.,(pplus+pminus-2*pempty)/2))/abs(r)


def check_local():
    # An accessible qubit entangled with an emitted bin. Each destination routing
    # is a vacuum-preserving isometry, applied after the bin has left the source.
    amplitudes = np.array([[.2+.4j, .1j],[.55,-.4+.1j]],complex)
    amplitudes /= np.linalg.norm(amplitudes)
    expected = amplitudes@amplitudes.conj().T
    for eta in (0.,.2,.5,.8,1.):
        splitter = np.array([[1,0,0],[0,math.sqrt(eta),1j*math.sqrt(1-eta)]])
        pair = amplitudes@splitter
        assert np.allclose(pair@pair.conj().T,expected)
        assert np.isclose(np.linalg.norm(pair[:,1])**2,
                          eta*np.linalg.norm(amplitudes[:,1])**2)


def calculate():
    config=json.loads((HERE/"inputs.json").read_bytes())
    weights=np.array(config["forward_magnitudes"])*np.exp(1j*np.array(config["forward_phases_rad"]))
    r,d=config["mirror_amplitude"],config["direct_amplitude"]
    empty=abs(d)**2
    echoes=weights**2
    probabilities=np.array([[abs(d+r*w)**2,abs(d-r*w)**2,empty] for w in echoes])
    counts=np.array([mode_read(*record,r) for record in probabilities])
    eta=float(sum(abs(weights)**2))
    assert np.allclose(counts,abs(weights)**2) and abs(sum(echoes))<1e-13
    eps=config["per_count_absolute_error"]
    intensities=np.mean(probabilities[:,:2],axis=1)-empty
    bracket=[float(np.sqrt(np.maximum(intensities+sign*2*eps,0)).sum()/abs(r)) for sign in (-1,1)]

    # With mutually independent passive forward and return contractions,
    # every point of the interval reconstructs the same round-trip products.
    ell=float(counts.sum())
    for forward_fraction in np.linspace(ell**2,1.,15):
        forward=np.sqrt(forward_fraction*counts/ell)
        reverse=np.sqrt(ell*counts/forward_fraction)
        assert abs(forward@forward-forward_fraction)<1e-12
        assert reverse@reverse <= 1+1e-12 and np.allclose(forward*reverse,counts)
    check_local()
    table=np.loadtxt(HERE/config["old_record"],delimiter=",",skiprows=1)
    assert table[-1,0] == 6
    named_click_bounds=[round(float(value*eta),10) for value in table[-1,[3,4]]]
    return {"all_route_source_tests_have_same_reduced_state_example":True,
            "named_terminal_forward_fraction":round(eta,10),
            "both_mirrored_return_probabilities":[round(float(abs(d+sign*r*sum(echoes))**2),10)
                                                   for sign in (1,-1)],
            "one_mode_plus_minus_matched":np.round(probabilities,10).tolist(),
            "inferred_reciprocal_energy_shares":counts.round(10).tolist(),
            "conditional_at_least_one_arrival_lower_bounds_central_and_lower_P1_unit_release":named_click_bounds,
            "per_count_error":eps,"permitted_sum_interval":np.round(bracket,10).tolist(),
            "without_reciprocity_sharp_interval_zero_direct_passive_model":[round(ell**2,10),1.]}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(calculate(),indent=2)+"\n").encode()
    path=HERE/"results.json"
    if args.check or path.exists():
        if path.read_bytes()!=raw:
            raise ValueError("Frozen routing results differ")
    else:
        with path.open("xb") as dest:
            dest.write(raw)
    print("2386",hashlib.sha256(raw).hexdigest()[:12])
