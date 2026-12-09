"""Source-selective recoil in the measured paired lithium gas and a dilute halo limit."""
from argparse import ArgumentParser
from pathlib import Path
import json
import math

import numpy as np


def source_weights(up, down):
    g_up, g_down = 1/up, 1/down
    normal = 2*(g_up**2+g_down**2)
    return [(g_up+g_down)**2/normal, (g_up-g_down)**2/normal]


def statics(diagonal, cross, error, weights):
    asymmetry = weights[0]-weights[1]
    value = diagonal+asymmetry*cross
    half_box = error*(1+abs(asymmetry))
    return {"static": value, "input_box": [value-half_box, value+half_box],
            "centroid_kHz": 132/value}


def halo(qa, recoil, x_error):
    def form(u):
        return math.atan(u/2)/(u/2)

    # Integrate the radial probability, independent of the analytic arctangent.
    t = np.linspace(0., 32., 32001)
    for u in [qa, qa/2]:
        radial = np.exp(-t)*np.sinc((t*u/2)/math.pi)
        trap = np.sum((radial[:-1]+radial[1:])/2)*float(t[1])
        assert abs(trap-form(u)) < 2e-7
    inferred = .38/form(qa)
    elastic = form(qa/2)**2
    return {"qa": qa, "isolated_dimer_static_cross": form(qa),
            "pure_dimer_elastic_density_fsum_fraction": elastic,
            "independent_atom_dimer_mixture_fraction": inferred,
            "mixture_density_elastic_fsum_fraction": inferred*elastic,
            "mixture_density_elastic_fraction_box":
                [(x/form(qa))*elastic for x in [.38-x_error,.38+x_error]],
            "bound_pair_elastic_frequency_kHz": recoil/2,
            "dissociation_threshold_at_rest_kHz": recoil*(.5+2/qa**2)}


def compute():
    detunings = {"nominal_density":[584,662], "spin":[-39,39], "proposed":[39,117]}
    weights = {key:source_weights(*values) for key,values in detunings.items()}
    for w in weights.values():
        assert abs(sum(w)-1) < 1e-14
    samples = {}
    for name, diagonal, cross in [("unitarity",1.02,.17),("BEC_side",1.03,.38)]:
        sample = {key:statics(diagonal,cross,.04,w) for key,w in weights.items()}
        spin = sample["spin"]
        # For positive response with integral S and first moment 1: m1(y>1)>=1-S.
        sample["spin_fsum_above_atomic_recoil_lower"] = 1-spin["static"]
        sample["spin_fsum_above_atomic_recoil_lower_worst_box"] = 1-spin["input_box"][1]
        samples[name] = sample
    return {"primary": "https://doi.org/10.1103/PhysRevLett.109.050403",
            "frequency_kHz":132, "detunings_MHz":detunings, "density_spin_weights":weights,
            "normalized_source_predictions":samples, "isolated_halo_limit":halo(4.5,132.,.04)}


def rounded(value):
    if isinstance(value,dict):
        return {key:rounded(v) for key,v in value.items()}
    if isinstance(value,list):
        return [rounded(v) for v in value]
    return round(value,9) if isinstance(value,float) else value


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = rounded(compute())
    target = Path(__file__).with_name("independent_results.json")
    if args.check:
        if data != json.loads(target.read_text(encoding="utf-8")):
            raise SystemExit("3136 independent mismatch")
        print("3136 independent OK")
    else:
        target.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
