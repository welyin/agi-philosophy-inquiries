"""Check the recorded spin-lock linewidths and a matched-mean backaction test."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# Yan et al., Phys. Rev. Lett. 120, 260504, Figs. 3-4 and accompanying text.
# Values are reported approximate central frequencies in MHz, not confidence intervals.
SAMPLES = [
    {"cavity_decay": 1.69, "coherent_half_width": .83, "thermal_half_width": 1.61},
    {"cavity_decay": 1.50, "coherent_half_width": 1.10, "thermal_half_width": 2.00}]


def line(f, peak, width):
    return 2 * width / (width**2 + (f-peak)**2)


def checks():
    samples = []
    for sample in SAMPLES:
        k = sample["cavity_decay"]
        coh, th = sample["coherent_half_width"], sample["thermal_half_width"]
        samples.append({
            "cavity_scale_mhz": k,
            "predicted_half_widths_mhz": [k/2,k],
            "reported_half_widths_mhz": [coh,th],
            "measured_minus_predicted_mhz": [coh-k/2,th-k],
            "thermal_to_coherent_width_ratio":th/coh})
    k = SAMPLES[0]["cavity_decay"]
    f = 1.
    detunings = {}
    for delta in [-1.,0.,1.]:
        plus = line(f,-delta,k/2)
        minus = line(-f,-delta,k/2)
        detunings[str(delta)]={"S_minus_over_S_plus":minus/plus,
                               "normalized_S_minus_minus_S_plus":(minus-plus)/(minus+plus)}
    n = .1
    fstar = k*math.sqrt((1-n)/(2*(1+2*n)))
    coh = lambda f: n*line(f,0,k/2)
    thermal = lambda f: n*(n+1)*line(f,0,k)
    assert np.isclose(coh(fstar),thermal(fstar))
    # Direct transform of the independent time-domain correlation, no fit to the widths.
    # t is in us and f is in MHz (hence the explicit 2 pi).
    t = np.linspace(0,8,100001)
    ts = t[1] - t[0]
    transform_residual = 0.
    for width, peak in ((k/2,-1),(k,0)):
        for ftest in (0, .5, 1., fstar):
            ct=np.exp(-2*np.pi*width*t)*np.cos(2*np.pi*(ftest-peak)*t)
            numerical=2*ts*(np.sum(ct)-.5*(ct[0]+ct[-1]))
            analytic=line(ftest,peak,width)/(2*np.pi)
            transform_residual=max(transform_residual,abs(analytic-numerical))
    assert transform_residual<2e-8
    return {"samples":samples,"detuned_first_sample_1mhz":detunings,
            "matched_mean_proposed_first_sample":{
                "mean_each":n,"thermal_over_coherent_zero_frequency":thermal(0)/coh(0),
                "crossing_mhz":fstar,"thermal_over_coherent_at_3mhz":thermal(3)/coh(3)},
            "maximum_transform_absolute_residual_us":transform_residual}


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):
        return [clean(v) for v in x]
    return float(f"{x:.10g}") if isinstance(x,float) else x


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    obj=clean(checks())
    dest=HERE/"independent_results.json"
    if args.check:
        actual=json.loads(dest.read_text(encoding="utf-8"))
        # The Fourier quadrature residual is sensitive to summation order below 1e-16.
        delta=abs(actual.pop("maximum_transform_absolute_residual_us")
                  - obj.pop("maximum_transform_absolute_residual_us"))
        assert delta < 3e-14 and actual==obj
        print("3243 independent verified")
    else:
        dest.write_text(json.dumps(obj,indent=2)+"\n",encoding="utf-8")
