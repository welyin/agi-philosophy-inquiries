"""Annular force balance and an azimuthal ambiguity in a finite fluid cell."""
import argparse
import hashlib
import json
import math
from pathlib import Path


RESULT = Path(__file__).with_name("independent_results.json")


def calculate():
    waist = 14.6
    ratio = math.exp(-1)
    radial_edges = [waist*math.sqrt(j/2) for j in range(5)]
    fractions = [(1-ratio)*ratio**j for j in range(4)]
    amplitudes = [f*.86-.17 for f in fractions]
    heldout = amplitudes[2]+ratio*(amplitudes[2]-amplitudes[1])
    assert abs(heldout-amplitudes[3])<1.e-14
    assert abs((amplitudes[2]-amplitudes[1])**2
               -(amplitudes[3]-amplitudes[2])*(amplitudes[1]-amplitudes[0])) < 1e-14
    harmonic = []
    for j in range(4):
        # Independent integral of an angularly modulated, everywhere positive load.
        lo, hi = j/2, (j+1)/2
        e2 = (math.exp(-2*lo)-math.exp(-2*hi))/2
        e3 = (math.exp(-3*lo)-math.exp(-3*hi))/3
        target = .25*(1-e3/e2)
        mass = moment = 0.
        for k in range(400):
            s = lo+(hi-lo)*(k+.5)/400
            for n in range(12):
                h=math.cos(4*math.pi*(n+.5)/12)
                pressure = math.exp(-2*s)*(1+.5*(1-math.exp(-s))*h)
                mass += pressure
                moment += pressure*h
        assert abs(moment/mass - target)<1e-7
        harmonic.append(round(target,9))
    return {"source_example_waist_um":waist,
            "four_equal_annuli_outer_radii_um":[round(v,6) for v in radial_edges[1:]],
            "predicted_normal_force_fraction_per_ring":[round(v,10) for v in fractions],
            "predicted_fraction_within_outer_radius":round(sum(fractions),10),
            "ratio_of_successive_ring_pressure_differences_if_gaussian": round(ratio,10),
            "fourth_residual_bound_in_units_of_max_single_ring_error":round(2*(1+ratio),10),
            "unseen_second_angular_harmonic_fraction_in_alternative":harmonic}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=json.dumps(calculate(),sort_keys=True,indent=2,ensure_ascii=False)+"\n"
    if args.check:
        if RESULT.read_text(encoding="utf-8") != data:
            raise SystemExit("stored results differ")
    else:
        RESULT.write_bytes(data.encode("utf-8"))
    print(hashlib.sha256(data.encode("utf-8")).hexdigest()[:12])
