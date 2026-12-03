"""Ground-state charged-current response of 71Ga: radial and source holdouts."""
import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
# PRL 137, 131805 (2026), Table I and Eq. (12), final (v4) parametrizations.
# Entries are coefficient, radial power of rho_TD, width, centre, in fm units.
PROFILES = {
    "mDG": [(-.1498, 1, 1.192, 2.6192), (.3462, 2, 1.3793, .466405)],
    "mTG": [(3.514009, 1, 1.9457, .0029), (4.53567, 2, 1.3809, .8595),
            (-1.5007, 3, 1.14085, 1.513)],
}
PRINT_ROUNDING = {
    "mDG": [(.00005, .0005, .00005), (.00005, .00005, .0000005)],
    "mTG": [(.0000005, .00005, .00005), (.000005, .00005, .00005),
            (.00005, .000005, .0005)],
}


def radial(profile, step, cutoff):
    area = []
    moments = []
    bessel = []
    for i in range(round(cutoff / step)):
        r = (i + .5) * step
        c = sum(a * r ** (p + 2) * math.exp(-.5 * ((r - centre)/width)**2)
                for a, p, width, centre in profile)
        area.append(c * step)
        moments.append(c * r**2 * step)
        x = .1 * r  # momentum divided by hbar, in inverse fm
        bessel.append(c * step * math.sin(x)/x)
    signed = math.fsum(area)
    total = math.fsum(abs(x) for x in area)
    ratio = math.fsum(bessel) / signed
    return {
        "signed_over_unsigned_magnitude": abs(signed)/total,
        "signed_over_larger_lobe_magnitude": 2*abs(signed)/(total+abs(signed)),
        "signed_radial_moment_fm2": math.fsum(moments)/signed,
        "amplitude_q_point1_over_q0": ratio,
        "squared_amplitude_q_point1_over_q0": ratio**2,
    }


def integral_box(profile, rounding):
    # Interval Darboux enclosures of the Gaussian-polynomial integral in each
    # cell, plus an exponential tail from a bound on its logarithmic derivative.
    # |d sinc(x)/dx|<=1/2 by its angular-average representation.
    h = .0001
    cutoff = 24
    sums = [[0.,0.] for _ in range(4)]
    momenta = (0., .1, .35, .5)
    central = [0.]*len(momenta)
    for i in range(round(cutoff/h)):
        left, right = i*h, (i+1)*h
        lo, hi = 0., 0.
        for (a, p, width, centre), (da, dw, dc) in zip(profile,rounding):
            dmin = max(0., left-centre-dc, centre-dc-right)
            dmax = max(abs(left-centre-dc), abs(right-centre+dc))
            gmin = left**(p+2)*math.exp(-.5*(dmax/(width-dw))**2)
            gmax = right**(p+2)*math.exp(-.5*(dmin/(width+dw))**2)
            if a > 0:
                lo += (a-da)*gmin
                hi += (a+da)*gmax
            else:
                lo += (a-da)*gmax
                hi += (a+da)*gmin
        mid = (left+right)/2
        nominal = sum(a*mid**(p+2)*math.exp(-.5*((mid-c)/w)**2)
                      for a,p,w,c in profile)
        for j,q in enumerate(momenta):
            sinc = math.sin(mid*q)/(mid*q) if q else 1.
            central[j] += h*nominal*sinc
            smin,smax = sinc-h*q/4,sinc+h*q/4
            sides = (lo*smin,lo*smax,hi*smin,hi*smax)
            sums[j][0] += h*min(sides)
            sums[j][1] += h*max(sides)
    tail = 0.
    for (a,p,width,centre), (da,dw,dc) in zip(profile,rounding):
        sigma, mu, n = width+dw, centre+dc, p+2
        k = (cutoff-mu)/sigma**2 - n/cutoff
        tail += (abs(a)+da)*cutoff**n*math.exp(-.5*((cutoff-mu)/sigma)**2)/k
    # Inflate the displayed intervals for floating-point accumulation.
    pad = tail+1e-7
    def bound(j,k):
        denominator, numerator = ([sums[i][0]-pad,sums[i][1]+pad] for i in (k,j))
        if denominator[0]*denominator[1] <= 0:
            return None
        ratios = [a/b for a in numerator for b in denominator]
        lo,hi=min(ratios),max(ratios)
        interval = (0. if lo <= 0 <= hi else min(lo*lo,hi*hi),max(lo*lo,hi*hi))
        return [math.floor(interval[0]*1e5)/1e5,math.ceil(interval[1]*1e5)/1e5]
    return {
        "squared_point1_over_zero_box":bound(1,0),
        "squared_point5_over_point35_nominal":round((central[3]/central[2])**2,8),
        "squared_point5_over_point35_box":bound(3,2),
    }


def calculate():
    results = {}
    for name, profile in PROFILES.items():
        fine = radial(profile, .0005, 34)
        coarse = radial(profile, .001, 28)
        assert all(abs(fine[k] - coarse[k]) < 2e-7 * (1+abs(v))
                   for k,v in fine.items())
        results[name] = {k:round(v,8) for k,v in fine.items()}
        results[name]["printed_parameter_rounding_test"] = integral_box(
            profile,PRINT_ROUNDING[name])
    # Castillo et al. Table 1, nonfactorized ground-state channels Cr, Ar.
    predictions = {"NSM_central": (5.26,6.30), "mDG": (4.50,5.24),
                   "mTG": (4.39,5.10)}
    ratios = {k:a/c for k,(c,a) in predictions.items()}
    # Largest width in independent per-source bounded relative error allowing
    # two source ratio boxes to be strictly separated, at arbitrary common gain.
    def disjoint_each(r_high, r_low):
        x = math.sqrt(r_high/r_low)
        return (x-1)/(x+1)
    floor_nsm = (6.30-.01)/(5.26+.01)
    results["sources"] = {
        "Ar_over_Cr": {k:round(v,8) for k,v in ratios.items()},
        "one_width_data_rectangle": [round((5.21-.72)/(4.44+.33),8),
                                    round((5.21+.72)/(4.44-.33),8)],
        "independent_rate_fractional_error_required_NSM_vs_either_printed_fit":
            round(disjoint_each(ratios["NSM_central"], max(ratios["mDG"],ratios["mTG"])),8),
        "same_if_NSM_sigma_cr_ar_allowed_each_point01":
            round(disjoint_each(floor_nsm, max(ratios["mDG"],ratios["mTG"])),8),
        "required_epsilon_times_weighted_variation_for_central_ground_extraction":
            [round(1-math.sqrt(4.44/5.26),8), round(1-math.sqrt(5.21/6.30),8)],
    }
    # One detector's printed EC ratios, direct measurements. Knot K and shell
    # rates rescaled only within the K+L1+L2+M inventory.
    low = .118-.001 + .0014-.0003 + .0214-.0004
    high = .118+.001 + .0014+.0003 + .0214+.0004
    results["K_conditional_fraction_in_CONUS_last_four_groups"] = [
        round(1/(1+high),8), round(1/(1+low),8)]
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(), indent=2)+"\n").encode()
    target = HERE/"independent_results.json"
    if args.check:
        if target.read_bytes() != data:
            raise SystemExit("1998 independent results differ")
    else:
        target.write_bytes(data)
    print("1998 independent", hashlib.sha256(data).hexdigest()[:12])
