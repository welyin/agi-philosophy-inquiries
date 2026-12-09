import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "independent_results.json"

from numpy.polynomial.hermite import hermgauss

def compute(cfg):
    sg=cfg["stern_gerlach"]
    slope=(sg["g_state"]["moment_muB"]-sg["l_state"]["moment_muB"])*sg["moment_unit_kHz_per_G"]
    gap=2*sg["single_pass_half_gap_kHz"][0]
    # Independent diagnostic using separately reported readout scales, not a reconstructed noise trace.
    nu=200.; time=1.; offset=np.sqrt(nu**2-gap**2)/slope
    x,w=hermgauss(72); w=w/np.sqrt(np.pi)
    def contrast(center,sigma,t):
        shifts=np.hypot(gap,slope*(center+np.sqrt(2)*sigma*x))-np.hypot(gap,slope*center)
        return np.sum(w*np.exp(2j*np.pi*t*shifts))
    lo,hi=0.,.0008
    for _ in range(58):
        mid=(lo+hi)/2
        if abs(contrast(offset,mid,time))>.5: lo=mid
        else: hi=mid
    sigma=(lo+hi)/2
    detuned=contrast(offset,sigma,time)
    centered=contrast(0,sigma,time)
    linear=np.sqrt(2*np.log(2))/(2*np.pi*time*slope*np.sqrt(1-(gap/nu)**2))
    quadratic=2*np.pi*time*slope**2*sigma**2/gap
    centered_approx=(1+quadratic**2)**(-.25)
    np.testing.assert_allclose(abs(centered),centered_approx,atol=1e-8)
    return dict(detuned_frequency_kHz=nu,time_ms=time,gap_kHz=gap,offset_G=offset,
                slope_kHz_per_G=slope,field_spread_mG=1000*sigma,
                linear_width_mG=1000*linear,detuned_contrast=abs(detuned),center_contrast=abs(centered),
                center_phase_shift_radians=np.angle(centered),quadratic_center_contrast=centered_approx,
                normalized_two_sample_covariance_same_phase=.5**2/8)


def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key], saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for x, y in zip(actual, saved):
            compare(x, y)
    else:
        np.testing.assert_allclose(actual, saved, rtol=2e-7, atol=1e-8)


if __name__ == "__main__":
    result = compute(json.loads((HERE / "inputs.json").read_bytes()))
    output = HERE / OUTPUT
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
