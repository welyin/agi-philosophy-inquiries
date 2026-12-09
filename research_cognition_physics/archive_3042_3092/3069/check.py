"""Endpoint-rate composition: bond partition, paired work and held-out spectroscopy."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def run():
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    prm, wg = cfg["model"], cfg["waveguide"]
    gap, j, eta, step = (prm[k] for k in ("local_gap","rest_exchange","log_gain","finite_difference_step"))
    laws = {"factorized":lambda a,b: math.sqrt(a*b),
            "arithmetic":lambda a,b: (a+b)/2,
            "harmonic":lambda a,b: 2*a*b/(a+b)}
    out = {}
    for name,law in laws.items():
        def matrix(e):
            left, right = math.exp(e), math.exp(-e)
            return np.array([[gap*left,j*law(left,right)],[j*law(left,right),gap*right]])
        mat = matrix(eta)
        energies, modes = np.linalg.eigh(mat)
        freq = (energies[1]-energies[0])/2
        peak = math.pi/(2*freq)
        propagator = (modes*np.exp(-1j*energies*peak))@modes.T
        transit = abs(propagator[1,0])**2
        slope = (matrix(eta+step)-matrix(eta-step))/(2*step)
        change = float(2*slope[0,1])
        detector = law(2,1)*law(1,0.5)
        gain = law(2,0.5)
        out[name] = {"exchange_at_reciprocal_rates":float(mat[0,1]),"transition_peak":float(transit),
                     "first_peak_time_hbar_over_J":peak,"generalized_load_plus_minus":change,
                     "separate_gain_product_minus_final":detector-gain}
        assert math.isclose(transit, mat[0,1]**2/(freq**2))
    assert abs(out["factorized"]["generalized_load_plus_minus"])<1e-8
    assert math.isclose(out["arithmetic"]["generalized_load_plus_minus"],1.5,rel_tol=1e-8)
    assert math.isclose(out["harmonic"]["generalized_load_plus_minus"],-0.96,rel_tol=1e-8)
    gamma,dg = wg["single_FWHM_MHz"]
    return {"model_predictions":out,"bright_width_range_from_single_MHz":[2*(gamma-dg),2*(gamma+dg)],
            "reported_bright_width_MHz":wg["bright_width_MHz"],
            "other_bare_exchange_doublet_MHz":wg["other_single_width_MHz"][0],
            "other_reported_transmission_split_MHz":wg["approx_transmission_peak_split_MHz"]}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result=run()
    if parser.parse_args().check:
        ref=json.loads((HERE/"results.json").read_text(encoding="utf8"))
        for name,row in result.pop("model_predictions").items():
            frozen=ref["model_predictions"].pop(name)
            for key,value in row.items():
                assert math.isclose(value,frozen[key],abs_tol=5e-10,rel_tol=2e-10)
        assert not ref.pop("model_predictions") and ref==result
        print("3069 port gain, spectroscopy and conjugate work checks verified")
    else:
        print(json.dumps(result,indent=2))
