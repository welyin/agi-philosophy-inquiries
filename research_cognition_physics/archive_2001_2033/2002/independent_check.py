"""Finite-distance paired tides of two freely mass-centered settled sources."""
import argparse
from fractions import Fraction as F
import hashlib
import json
from math import comb
from pathlib import Path


HERE = Path(__file__).resolve().parent


def settled(error, gap):
    # Use M=L=G=1. The marked reservoir occupies the positive end.
    right = (1-gap)/2 + error*gap
    left = 1-right
    bodies = [(right,left), (left,-right)]
    assert sum(m*z for m,z in bodies)==0
    return bodies


def moment(bodies, l):
    return sum(m*z**l for m,z in bodies)


def pair(bodies, radius):
    tides = [sum(2*m/abs(s*radius-z)**3 for m,z in bodies) for s in (1,-1)]
    return (tides[0]+tides[1])/2, (tides[0]-tides[1])/2


def brief(number):
    return float(format(float(number), ".12g"))


def calculate():
    gap=F(1,100)
    b0,b1=[settled(e,gap) for e in (0,1)]
    for l in range(11):
        assert moment(b0,l)==(-1)**l*moment(b1,l)
    assert moment(b0,3)==gap*(1-gap**2)/4
    source=json.loads((HERE/"../../archive_1966_2000/2000/results.json").read_bytes())
    fits=source["identical_one_link_calibrations_and_all_received_word_laws"]
    radii=[F(2),F(4),F(8)]
    gains=[]
    for radius in radii:
        even,odd=pair(b0,radius)
        assert pair(b1,radius)==(even,-odd)
        assert odd>0
        leading=2*comb(5,2)*moment(b0,3)/radius**6
        gains.append({"R_over_L":int(radius), "even_tide":brief(even),"odd_tide_if_correct":brief(odd),
                      "octupole_leading":brief(leading),"fraction_leading_over_exact":brief(leading/odd)})
    examples={}
    known=pair(b0,radii[0])[1]
    for name,row in fits.items():
        fidelity=F(row["Bell_fidelity"])
        readings=[]
        for r in radii:
            even,odd=pair(b0,r)
            pe,po=pair(b1,r)
            assert fidelity*even+(1-fidelity)*pe==even
            measured=fidelity*odd+(1-fidelity)*po
            assert (1+measured/odd)/2==fidelity
            readings.append(brief(measured))
        examples[name]={"F":str(fidelity),"odd_tides":readings}
    ratio=pair(b0,radii[1])[1]/known
    wrong=[(b1[i][0],b0[i][1]) for i in (0,1)]
    assert moment(wrong,1)==gap
    displacement=F(1,10**5)
    r=radii[0]
    zmax=max(abs(z) for _,z in b0+b1)
    offset_bound=6*displacement/(r-zmax-displacement)**4
    return {"original_bath_initial_zero_fraction":"9/16","gap_over_total_mass":str(gap),
            "tidal_units":"G M / L^3", "two_mass_octupole_over_ML3":str(moment(b0,3)),
            "wrong_unpaid_dipole_over_ML":str(moment(wrong,1)), "two_end_calibrations":gains,
            "second_over_first_odd_response":brief(ratio),"frame_mixture_holdouts":examples,
            "coordinate_offset_over_L":str(displacement),
            "worst_F_error_from_offset_given_exact_gain_at_R2":brief(offset_bound/(2*known))}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    serialized=json.dumps(calculate(),indent=2)+"\n"
    target=HERE/"independent_results.json"
    if args.check:
        if target.read_text(encoding="utf-8")!=serialized:
            raise SystemExit("closed multipole response changed")
    else:
        target.write_text(serialized,encoding="utf-8")
    print("2002 independent",hashlib.sha256(serialized.encode()).hexdigest()[:12])
