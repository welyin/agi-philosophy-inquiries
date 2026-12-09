"""Three heralded photons: compute output rates directly by creation operators."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


def output(phi):
    gram = np.full((3,3), .5, dtype=complex) + .5*np.eye(3)
    gram[2,0] *= np.exp(1j*phi)
    gram[0,2] = gram[2,0].conjugate()
    eig, vectors = np.linalg.eigh(gram)
    assert min(eig) >= -1.e-12
    internal = np.sqrt(np.maximum(eig,0))[:,None] * vectors.conj().T
    assert np.allclose(internal.conj().T @ internal,gram)
    spatial = np.exp(2j*np.pi*np.outer(range(3),range(3))/3)/math.sqrt(3)
    amplitudes = {(0,)*9:1}
    for port in range(3):
        next_state = {}
        for config, value in amplitudes.items():
            for a,b in itertools.product(range(3),repeat=2):
                idx = 3*a+b
                new = list(config)
                new[idx] += 1
                key = tuple(new)
                coeff = spatial[a,port]*internal[b,port]*math.sqrt(new[idx])
                next_state[key] = next_state.get(key,0) + value*coeff
        amplitudes=next_state
    probs={}
    for config,value in amplitudes.items():
        detected = tuple(sum(config[j:j+3]) for j in (0,3,6))
        probs[detected] = probs.get(detected,0.) + abs(value)**2
    assert abs(sum(probs.values())-1) < 1e-12
    assert abs(probs[1,1,1] - (1.25+.5*math.cos(phi))/9) < 1e-12
    return {''.join(map(str,key)):round(probs[key],10) for key in ((1,1,1),(2,1,0),(1,2,0),(3,0,0))}


def study():
    values = {label:output(phi) for label,phi in (("0",0),("pi",math.pi),("plus_pi_over_2",math.pi/2),("minus_pi_over_2",-math.pi/2))}
    a,b=values["plus_pi_over_2"],values["minus_pi_over_2"]
    assert a["111"]==b["111"] and a["210"]==b["120"] and a["210"]!=a["120"]
    return {"pair_overlap_moduli":[.5]*3,"fixed_pair_coin_per_output_pair":7/36,
            "ports_by_triad_phase":values,"ideal_111_visibility":.4,
            "measured_pair_count_fluctuation_mean_approx":.06,
            "measured_singles_max_variation_approx":.03,
            "source":"https://doi.org/10.1103/PhysRevLett.118.153603"}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    path=Path(__file__).with_name("independent_results.json")
    data=study()
    if args.check:
        assert json.loads(path.read_text(encoding="utf8"))==data
        print("3144 independent Fock calculation, complementary output rates and normalization checked")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")

