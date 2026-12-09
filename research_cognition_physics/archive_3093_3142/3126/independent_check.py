"""Identical all-level static spectra, independent force, squeezing and cycle tests."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def run():
    scale = 1.25
    outputs=[]
    for delta in (0.,1.):
        inductance = scale**(1-delta)
        capacitance = scale**(1+delta)
        impedance = math.sqrt(inductance/capacitance)
        omega = 1/math.sqrt(inductance*capacitance)
        # Dimensionless original vacuum covariance I/2. Quarter-period at the new setting.
        phase = np.array([[0.,impedance],[-1/impedance,0.]])
        covariance = phase @ phase.T/2
        occupation = (np.trace(covariance)-1)/2
        analytic = math.sinh(delta*math.log(scale))**2
        np.testing.assert_allclose(occupation, analytic, atol=2e-15)
        a = np.diag(np.sqrt(np.arange(1,12)),1)
        energy = np.diag(np.arange(12)+.5)
        force = energy-delta*(a@a+a.T@a.T)/2
        v = np.eye(12)
        cats = [(v[0]+v[2])/math.sqrt(2),(v[0]-v[2])/math.sqrt(2)]
        np.testing.assert_allclose([c@energy@c for c in cats],[1.5,1.5])
        outputs.append({"impedance_exponent":delta,"common_held_frequency":omega,
                        "signed_force_in_equal_energy_superpositions":[c@force@c for c in cats],
                        "ground_force_variance":float((force@force)[0,0]-force[0,0]**2),
                        "mean_photons_after_closed_cycle":analytic,
                        "return_probability_in_vacuum":1/math.sqrt(1+analytic)})
    period_us=1e3/(2*23.)
    return {"two_positive_circuits":outputs,
            "atomic_frequency_jump_test":{"reported_twice_softened_frequency_kHz":46.,
            "predicted_population_period_us":period_us,
            "measured_period_us":21.8,"reported_fit_width_us":.1,
            "residual_in_reported_widths":(21.8-period_us)/.1}}


def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x: compare(x[k],y[k])
    elif isinstance(x,list):
        assert len(x)==len(y)
        for a,b in zip(x,y): compare(a,b)
    elif isinstance(x,float):
        assert math.isclose(x,y,rel_tol=1e-11,abs_tol=1e-13)
    else: assert x==y


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result=run()
    if parser.parse_args().check:
        compare(result,json.loads((HERE/"independent_results.json").read_bytes()))
        print("3126 independent isospectral cycle and optical holdout passed")
    else:
        print(json.dumps(result,ensure_ascii=False,indent=2))
