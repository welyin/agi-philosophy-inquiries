"""Beam reversal and paired hemispheres: a signed two-body helicity check."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

HERE=Path(__file__).resolve().parent


def integrate_observables(matrix, helicity, low, high, beam_pol):
    nodes, weights=leggauss(6)
    x=(low+high)/2+(high-low)*nodes/2
    wx=(high-low)*weights/2
    values=np.zeros((2,2))
    for hemisphere, sign in enumerate((1,-1)):
        for a in (-1,1):
            for b in (-1,1):
                strength=matrix[(a+1)//2][(b+1)//2]*(1+a*beam_pol)/2
                angle=np.dot(wx,(1+a*b*sign*x)**2)
                density=(1-helicity*b*nodes)/2
                values[hemisphere,0] += strength*angle*np.dot(weights,density)
                values[hemisphere,1] += strength*angle*np.dot(weights,density*nodes)
    return values


def solve():
    a,b=.2,.7
    factor=(b*b-a*a)/(3*(b-a+(b**3-a**3)/3))
    h,stat,syst=-.93,.10,.04
    beam=[-.772,.772]
    mix=np.array([[(1-p)/2,(1+p)/2] for p in beam])
    outputs=[]
    for strengths in ([[1.,3.],[2.6,.1]],[[1.,.002],[.015,3.]]):
        measurements=[integrate_observables(strengths,h,a,b,p) for p in beam]
        pure=np.linalg.solve(mix,np.array(measurements).reshape(2,-1)).reshape(2,2,2)
        ratios=[]
        for i,hand in enumerate((-1,1)):
            v=pure[i]
            ratio=(v[0,1]-v[1,1])/(v[0,0]+v[1,0])
            assert abs(ratio+hand*h*factor)<2e-15
            ratios.append(round(float(ratio),9))
        outputs.append(ratios)
    sigma=math.hypot(stat,syst)
    return {"SLD_reported_pi_rho_combined":{"h":h,"stat":stat,"syst":syst,
                "polarized_tau_pair_candidates":4328},
            "paired_bins_cos_theta":[a,b],"moment_scale":round(factor,9),
            "forecast_for_pure_left_right_beams":outputs,
            "right_beam_propagated_one_sigma_if_using_SLD":round(factor*sigma,9),
            "unmixing_contrast_noise_gain":round(1/abs(beam[0]),7),
            "incoherent_right_fraction_if_two_massless_helicities":round((1+h)/2,9),
            "right_fraction_simple_gaussian_sigma":round(sigma/2,9)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    raw=(json.dumps(solve(),indent=2)+"\n").encode()
    file=HERE/"independent_results.json"
    if parser.parse_args().check:
        assert file.read_bytes()==raw
        print("2554 independent",hashlib.sha256(raw).hexdigest()[:12])
    else:
        file.write_bytes(raw)
