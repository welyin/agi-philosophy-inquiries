"""Equal one-photon flux and different finite-window current covariance."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path


RESULTS = Path(__file__).with_name("independent_results.json")


def sinc(x):
    return math.sin(x)/x if x else 1.0


def quadrature(center, band, halfwidth, resolution):
    samples=[math.pi/2+halfwidth*((2*i+1)/resolution-1) for i in range(resolution)]
    window_norm=sum(sinc(band*t) for t in samples)
    amplitude=sum(sinc(band*t)*cmath.exp(1j*center*t) for t in samples) / window_norm
    return (amplitude*amplitude).real


def calculate():
    centers=(2.,3.,4.)
    halfband=.25
    h=math.pi/32
    energies=[2*halfband/math.log((w+halfband)/(w-halfband)) for w in centers]
    low_wt=(energies[2]-energies[1])/(energies[2]-energies[0])
    assert abs(low_wt*energies[0]+(1-low_wt)*energies[2]-energies[1]) < 1e-14
    coeff=low_wt*energies[0]/energies[1]
    values=[quadrature(w,halfband,h,4096) for w in centers]
    coarse=[quadrature(w,halfband,h,2048) for w in centers]
    assert max(abs(x-y) for x,y in zip(values,coarse)) < 2e-8
    mixed=coeff*values[0]+(1-coeff)*values[2]
    assert values[1] <= -math.cos(6*h)
    assert mixed >= math.cos(8*h)
    for t in (0.,0.24,1.88,17.2):
        envelope=sinc(halfband*t)**2
        assert abs(envelope*(low_wt*energies[0]+(1-low_wt)*energies[2])
                   - envelope*energies[1]) < 2e-15
    return {"frequency_unit":"omega0; time is in 1/omega0",
            "one_photon_bands_center":list(centers),"half_bandwidth":halfband,
            "mean_energies_in_hbar_omega0":[round(x,10) for x in energies],
            "low_band_probability_in_two_band_mixture":round(low_wt,10),
            "full_gate_width_per_probe":round(2*h,10),
            "gate_center_separation":round(math.pi,10),
            "normalized_vacuum_subtracted_current_correlations_midband_and_mixture":
            [round(values[1],7),round(mixed,7)],
            "rigorous_upper_for_midband_lower_for_mixture":
            [round(-math.cos(6*h),10),round(math.cos(8*h),10)],
            "mean_energy_matched_but_one_photon_band_supports_disjoint":True}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=json.dumps(calculate(),indent=2,sort_keys=True,ensure_ascii=False)+"\n"
    if args.check:
        if RESULTS.read_text(encoding="utf-8") != data:
            raise SystemExit("stored results differ")
    else:
        RESULTS.write_bytes(data.encode("utf-8"))
    print(hashlib.sha256(data.encode("utf-8")).hexdigest()[:12])
