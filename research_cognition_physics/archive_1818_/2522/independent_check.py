"""Three controlled kicks and two real passive bath contacts on matched thermal modes."""

import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent


def inner_left(a,b):
    return sum(x*y.conjugate() for x,y in zip(a,b))


def sum_vectors(vectors):
    return tuple(sum(part) for part in zip(*vectors))


def signed(v,s):
    return tuple(s*x for x in v)


def phase_word(vectors):
    return sum(inner_left(left,right).imag for i,left in enumerate(vectors) for right in vectors[i+1:])


def calculate():
    a,b,r,n=.35,.35,.8,.4
    t=math.sqrt(1-r*r)
    # Final-coordinate order: source, retired bath 1, retired bath 2.
    first=(r*r*a,t*a,r*t*a)
    second=(1j*r*b,0j,1j*t*b)
    third=(r*r*a,0j,0j)
    diff=signed(sum_vectors([first,signed(third,-1)]),2)
    norm=inner_left(diff,diff).real
    contrast=math.exp(-(2*n+1)*norm/2)
    assert abs(diff[0])<1e-15 and math.isclose(norm,4*a*a*(1-r**4))
    outputs=[]
    for middle in (-1,1):
        # Relative path operator Ub† Ua, leftmost operator listed first.
        word=[first,signed(second,-middle),signed(third,-1),signed(third,-1),signed(second,middle),first]
        phase=phase_word(word)
        assert math.isclose(phase,4*middle*r**3*a*b)
        assert all(abs(x-y)<1e-15 for x,y in zip(sum_vectors(word),diff))
        for s in (-1,1):
            final=sum_vectors([signed(first,s),signed(second,middle),signed(third,-s)])
            expenditures=[abs(x)**2 for x in final]
            assert math.isclose(expenditures[0],r*r*b*b)
            assert math.isclose(sum(expenditures),a*a*(1-r**4)+b*b)
        z=contrast*cmath.exp(1j*phase)
        outputs.append({"middle_sign":middle,"phase_rad":phase,"real_kernel":z.real,"imag_kernel":z.imag})
    return {"r_amplitude":r,"equal_thermal_occupancy":n,"initial_kick_real":a,
            "middle_kick_imaginary":b,"closing_kick_real":r*r*a,
            "residual_difference_by_mode":[abs(z) for z in diff],
            "squared_leak_separation":norm,"unmonitored_visibility":contrast,
            "energy_excess_by_mode_over_hbar_omega":expenditures,
            "full_net_impulse_work_over_hbar_omega":sum(expenditures),
            "branch_kernels":outputs,"ideal_collective_read_and_feedforward_visibility":1.0}


def stable(x):
    if isinstance(x,dict):
        return {k:stable(v) for k,v in x.items()}
    if isinstance(x,list):
        return [stable(v) for v in x]
    if isinstance(x,float):
        return round(x,11) or 0.0
    return x


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(stable(calculate()),sort_keys=True,indent=2)+"\n").encode()
    path=HERE/"independent_results.json"
    if args.check:
        if path.read_bytes()!=raw:
            raise SystemExit("stored results differ")
    else:
        path.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])


if __name__=="__main__":
    main()
