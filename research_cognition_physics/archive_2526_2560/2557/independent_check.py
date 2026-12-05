"""Nested fluorescence masks and the highest phase harmonic of a candidate string pair."""
import argparse
import cmath
import hashlib
import itertools
import json
import math
from pathlib import Path

RESULT = Path(__file__).with_name("independent_results.json")


def gaussian(x, center, width, height):
    return height*math.exp(-0.5*((x-center)/width)**2)


def mask_test(loose, strict):
    a=.71
    d=loose*math.sqrt(2*math.log(2))
    def ratio(x):
        return gaussian(x, .42, strict, .16)/gaussian(x,.55,loose,.53)
    measured=math.sqrt(ratio(a+d)*ratio(a-d))/ratio(a)
    expected=2**(1-(loose/strict)**2)
    assert abs(measured-expected) < 1e-13
    return expected


def phase_test():
    x, y = (1,0,1), (0,1,0)
    bits = list(itertools.product((0,1),repeat=3))
    weights = [b-a for a,b in zip(x,y)]
    rates = [sum(v*s for v,s in zip(z,weights)) for z in bits]
    amp = [complex(k+1, (3*k+2)%7) for k in range(8)]
    norm = math.sqrt(sum(abs(a)**2 for a in amp))
    amp = [a/norm for a in amp]
    def parity(phi):
        tot=0j
        for i,z in enumerate(bits):
            for j,t in enumerate(bits):
                d=sum(a!=b for a,b in zip(z,t))
                tot += (amp[i].conjugate()*amp[j]*cmath.exp(1j*(rates[i]-rates[j])*phi)
                        *(.94**d)*(.04**(3-d)))
        assert abs(tot.imag) < 2e-15
        return tot.real
    phases=[2*math.pi*k/7 for k in range(7)]
    coefficient=sum(parity(phi)*cmath.exp(-3j*phi) for phi in phases)/7
    target=(.94**3)*amp[bits.index(y)].conjugate()*amp[bits.index(x)]
    assert abs(coefficient-target)<1e-14
    return {"number_of_phase_settings":7,"attenuation":round(.94**3,8),
            "example_complex_harmonic":[round(coefficient.real,10),round(coefficient.imag,10)]}


def calculate():
    return {"published_width_aggressive_and_conservative":[[.88,.05],[.53,.02]],
            "normalized_conservative_given_aggressive_at_aggressive_half_width":
            round(mask_test(.88,.53),9),
            "one_reported_error_rectangle_not_joint_ci":
            [round(mask_test(.93,.51),9),round(mask_test(.83,.55),9)],
            "three_atom_conditional_design":phase_test()}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=json.dumps(calculate(),indent=2,sort_keys=True,ensure_ascii=False)+"\n"
    if args.check:
        if RESULT.read_text(encoding="utf-8")!=data:
            raise SystemExit("stored results differ")
    else:
        RESULT.write_bytes(data.encode("utf-8"))
    print(hashlib.sha256(data.encode("utf-8")).hexdigest()[:12])
