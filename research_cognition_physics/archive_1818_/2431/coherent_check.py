"""Check a single energy-preserving Fourier stroke on the declared finite readout class."""
import argparse
from fractions import Fraction
import hashlib
import json
from math import comb,sqrt
from pathlib import Path

import numpy as np


def compute():
    base=json.loads(Path(__file__).with_name("results.json").read_bytes())
    rows=[]
    for shell in base["subshells"]:
        z=shell["shell_size"]
        r=shell["r"]
        sector=np.repeat([0,2,3],shell["weights_at_0_2_3"])
        cols=[]
        for k in (z-1,z-2,z//2):
            initial=np.zeros(z)
            initial[k]=1
            out=np.fft.fft(initial)/sqrt(z)
            cols.append(out)
            assert np.allclose(abs(out)**2,1/z)
            assert np.isclose(float(Fraction(shell["pair_visibility"])),
                              (4.-2*np.dot(sector,abs(out)**2))/12)
        gram=np.array(cols)@np.array(cols).conj().T
        assert np.allclose(gram,np.eye(3))
        rows.append({"r":r,"dimension":z,"max_input_rank":comb(14,r),
                     "joint_distance_lower_bound":str(1-Fraction(comb(14,r),z))})
    return {"round":2431,"tested_preparations_per_shell":3,"rank_and_readout":rows}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    path=Path(__file__).with_name("coherent_results.json")
    payload=(json.dumps(compute(),ensure_ascii=False,indent=2)+"\n").encode()
    if args.check or path.exists():
        assert path.read_bytes()==payload
    else:
        path.write_bytes(payload)
    print("2431 coherent",hashlib.sha256(payload).hexdigest()[:12])


if __name__=="__main__":
    main()
