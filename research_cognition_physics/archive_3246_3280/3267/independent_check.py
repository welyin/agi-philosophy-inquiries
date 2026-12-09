"""Transfer an experimental two-photon normalization across detector, angle and energy."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def window_shape(z):
    primitive = 2 * math.atanh(z) - z
    nodes, weights = np.polynomial.legendre.leggauss(64)
    x = (nodes+1) * z/2
    assert abs(primitive - z/2*np.sum(weights*(1+x*x)/(1-x*x))) < 1e-12
    return primitive


def calculate():
    inp = json.loads((HERE/"independent_inputs.json").read_bytes())
    anchor, target = inp["opal"], inp["aleph"]
    base, za, zb = anchor["calibration_pb"], anchor["cos_max"], target["cos_max"]
    anchor_unc = math.hypot(anchor["stat"],anchor["sys"])
    def transfer(z, energy):
        return (anchor["energy_GeV"]/energy)**2 * window_shape(z)/window_shape(za)
    out = {}
    for energy, seen, stat in zip(target["energies_GeV"],target["observed_pb"],target["stat_pb"]):
        ratio = transfer(zb,energy)
        predicted = base*ratio
        target_unc = math.hypot(stat,seen * target["systematic_relative"])
        total_unc = math.hypot(anchor_unc*ratio,target_unc)
        uniform_ratio = (zb/za) * (anchor["energy_GeV"]/energy)**2
        isotropic = base*uniform_ratio
        out[str(energy)] = [predicted,ratio*anchor_unc,seen-predicted,total_unc,isotropic,
                            (seen-isotropic)/math.hypot(target_unc,anchor_unc*uniform_ratio)]
    outer = transfer(anchor["nested_cos"],anchor["energy_GeV"])
    out["same_sample_nested_wide_prediction_and_actual"] = [outer*base,anchor["nested_pb"]]
    # Same energy calibration helps bound the contribution of a flat differential component
    # in a deliberately restricted nonnegative, noninterfering two-shape mixture.
    pole, flat = window_shape(zb)/window_shape(za),zb/za
    meas_ratio = target["observed_pb"][0]/base*(target["energies_GeV"][0]/anchor["energy_GeV"])**2
    frac = (pole-meas_ratio)/(pole-flat)
    out["calibration_window_flat_fraction_central_only"] = frac
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    output = calculate()
    stored = HERE/"independent_results.json"
    if parser.parse_args().check:
        saved=json.loads(stored.read_bytes())
        assert saved.keys()==output.keys()
        for k in saved:
            np.testing.assert_allclose(output[k],saved[k],rtol=1e-11,atol=1e-12)
    else:
        stored.write_text(json.dumps(output,indent=2)+"\n",encoding="utf8")
    print("3267 independent: OPAL angular normalization transferred to ALEPH angular and energy windows")
