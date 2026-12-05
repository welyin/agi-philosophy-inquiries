"""Optical transfer of a translated, finite tidal profile in the grouped receiver window."""

import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
IDENTITY = np.eye(2)
ZERO = np.zeros((2, 2))


def load(path):
    return json.loads((ROOT/path).read_bytes())


def drift(length):
    return np.block([[IDENTITY, length*IDENTITY], [ZERO, IDENTITY]])


def slab(curvatures, length, angle=0.):
    """Solve J''=-KJ for a real symmetric constant optical tidal matrix."""
    position, slope, recoil = [], [], []
    for tide in curvatures:
        frequency = math.sqrt(abs(tide))
        if tide > 0:
            c, s = math.cos(frequency*length), math.sin(frequency*length)/frequency
        elif tide < 0:
            c, s = math.cosh(frequency*length), math.sinh(frequency*length)/frequency
        else:
            c, s = 1., length
        position.append(c)
        slope.append(s)
        recoil.append(-tide*s)
    cs, sn = math.cos(angle), math.sin(angle)
    rotate = np.array([[cs,-sn],[sn,cs]])
    a,b,c = [rotate @ np.diag(values) @ rotate.T for values in (position,slope,recoil)]
    return np.block([[a,b],[c,a]])


def tune(target, function):
    lo,hi = 0.,1.
    assert function(lo) <= target < function(hi)
    for _ in range(75):
        mid = (lo+hi)/2
        if function(mid) > target:
            hi = mid
        else:
            lo = mid
    return (lo+hi)/2


def transfers(profile, centers, width):
    return [drift(14-s-width/2) @ profile @ drift(s-width/2-12) for s in centers]


def signature(history, dormant, fractions, shift):
    responses = [fractions[1]*item+(1-fractions[1])*dormant-
                 (fractions[0]*item+(1-fractions[0])*dormant) for item in history]
    a = [matrix[:2,:2] for matrix in responses]
    b = [matrix[:2,2:] for matrix in responses]
    step_a = a[1]-a[0]
    step_b = b[1]-b[0]
    second_b = b[2]-2*b[1]+b[0]
    np.testing.assert_allclose(a[2],2*a[1]-a[0],rtol=0.,atol=6e-15)
    np.testing.assert_allclose(b[2],2*b[1]-b[0]+2*shift*step_a,rtol=0.,atol=8e-15)
    return {
        "A_first_difference_xx":step_a[0,0],
        "B_first_difference_half_xx_minus_yy":(step_b[0,0]-step_b[1,1])/2,
        "B_second_difference_xx":second_b[0,0],
        "same_scalar_from_first_A":2*shift*step_a[0,0],
    }


def calculate():
    source = load("../1993/results.json")["states"]
    energy = load("../../archive_1855_1892/1865/results.json")["retuned"]["proper_gaps_a_b_KG"][1]
    mass = load("../../archive_1818_1854/1845/inputs.json")["receiver_rest_mass"]
    old = load("../../archive_1855_1892/1870/inputs.json")
    anchor = load("../../archive_1930_1965/1964/independent_results.json")
    shift = -energy/(2*mass)
    centers = [old["emitter_position"]+old["receiver_separation_from_emitter"]-
               shift*(old["emitter_position"]-t) for t in (0,1,2)]
    np.testing.assert_allclose(centers[:2],[x["right_arrival"] for x in anchor["te_zero_one"]],atol=8e-11)
    wc = [float(Fraction(1,4)+Fraction(3,14)),float(Fraction(1,4)+Fraction(13,112))]
    wq = [sum(wc)/2]*2
    np.testing.assert_allclose(wc,source["C"]["thermal_B_final_high_given_B2_0_1"],atol=1e-12)
    np.testing.assert_allclose(wq,source["Q"]["thermal_B_final_high_given_B2_0_1"],atol=1e-12)
    width = .08
    half = width/2
    strength = 4*math.pi*1e-3*mass/old["aperture_area"]
    assert abs(strength-anchor["flat_lens_inverse_focal_length"])<2e-11
    def weyl(amplitude):
        return slab([-amplitude,amplitude],half) @ slab([amplitude,-amplitude],half)
    r = tune(strength,lambda amplitude:-slab([amplitude,amplitude],width)[2,0])
    w = tune(strength,lambda amplitude:-weyl(amplitude)[2,0])
    profiles={"Ricci":slab([r,r],width), "Weyl":weyl(w)}
    # Distinct unknown dormant transfer allowed, common to B2 bins and schedules.
    dormant=drift(.95) @ slab([.001,-.001],.10,.21) @ drift(.95)
    comparison={}
    for name, profile in profiles.items():
        history=transfers(profile,centers,width)
        np.testing.assert_allclose(profile[2:,:2],-strength*IDENTITY,rtol=0.,atol=1e-14)
        for first,second in zip(history,history[1:]):
            np.testing.assert_allclose(second,drift(-shift)@first@drift(shift),rtol=0.,atol=2e-15)
        comparison[name]=signature(history,dormant,wc,shift)
        assert all(abs(value)<1e-14 for value in signature(history,dormant,wq,shift).values())
    assert abs(comparison["Weyl"]["B_first_difference_half_xx_minus_yy"])>1e-6
    # Two noncommuting symmetric sections test the unrestricted transverse formula.
    trial=slab([.14,-.23],half,.52) @ slab([-.21,.32],half,.03)
    signature(transfers(trial,centers,width),dormant,wc,shift)
    budget=.001
    ricci_trace_remainder=2*budget*math.expm1(width*budget)
    return {"release_centers_L0":centers,"center_step_L0":shift,"B2_weights_C":wc,"B2_weights_Q":wq,
            "width_L0":width,"target_minus_C_per_L0":strength,
            "Ricci_each_axis_per_L0_squared":r,"Weyl_positive_principal_tide_per_L0_squared":w,
            "full_C_group_contrast":comparison,"Q_group_contrast_all":0.,
            "Weyl_integral_norm_per_L0":width*w,"weak_profile_allowed_integral_norm_per_L0":budget,
            "trace_remainder_per_L0":ricci_trace_remainder,
            "certified_Ricci_integral_if_trace_error_1e_minus7":2*strength-ricci_trace_remainder-1e-7}


def stable(value):
    if isinstance(value,dict):
        return {key:stable(item) for key,item in value.items()}
    if isinstance(value,list):
        return [stable(item) for item in value]
    return round(float(value),14) or 0.


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=stable(calculate())
    data=(json.dumps(result,indent=2,ensure_ascii=False)+"\n").encode()
    filename=ROOT/"independent_results.json"
    if args.check:
        if result!=json.loads(filename.read_bytes()):
            raise SystemExit("1994 optical transfer result changed")
    else:
        filename.write_bytes(data)
    print("1994 independent",hashlib.sha256(data).hexdigest()[:12])
