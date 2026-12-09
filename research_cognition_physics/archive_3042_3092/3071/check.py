"""Two coupled physical clocks, the conjugate force and its equilibrium subtraction."""
import argparse
import json
import math
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
D = Decimal


def response(ratio, coupling, temperature):
    left, right = ratio**2, ratio**-2
    trace = left + right
    trace_derivative = 2*(left-right)
    gap = (trace**2 - 4*(1-coupling**2)).sqrt()
    modes = [((trace+gap)/2).sqrt(), ((trace-gap)/2).sqrt()]
    rates = [trace_derivative/(2*gap), -trace_derivative/(2*gap)]
    thermal_force = D(0)
    for mode, rate in zip(modes, rates):
        exp_beta = (mode/temperature).exp()
        thermal_force -= mode*rate*(exp_beta+1)/(2*(exp_beta-1))
    return modes, rates, thermal_force


def log_partition_free_energy(ratio, coupling, temperature):
    # Compute both eigenvalues by the trace/determinant quadratic formula
    # before differentiating the free energy numerically.
    trace = ratio**2 + ratio**-2
    determinant = 1-coupling**2
    larger = (trace+(trace**2-4*determinant).sqrt())/2
    total = D(0)
    for eigenvalue in (larger, determinant/larger):
        y = eigenvalue.sqrt()/(2*temperature)
        total += temperature*(y.exp()-(-y).exp()).ln()
    return total


def calculate(cfg):
    prm = cfg["reciprocal_protocol"]
    assert all(prm[key] == 1 for key in ("omega0", "hbar", "kB", "length"))
    ratio, coupling = D(prm["tuning_ratio"]), D(prm["coupling"])
    modes, rates, _ = response(ratio, coupling, D(1))
    numeric_modes = np.sqrt(np.linalg.eigvalsh(
        np.array([[float(ratio**2), float(coupling)], [float(coupling), float(ratio**-2)]])))
    assert np.allclose(numeric_modes, sorted(float(mode) for mode in modes), atol=1e-13)
    assert abs(modes[0]*modes[1]-(1-coupling**2).sqrt()) < D("1e-50")
    assert rates[0]+rates[1] == 0
    trace_derivative = 2*(ratio**2-ratio**-2)
    asymptotic = -coupling**2*trace_derivative/60480
    step = D("1e-13")
    samples = []
    for t in map(D, prm["temperatures"]):
        force = response(ratio, coupling, t)[2]
        uncoupled_force = response(ratio, D(0), t)[2]
        difference = force - uncoupled_force
        direct = sum(log_partition_free_energy(ratio*(sign*step).exp(), k, t)*sign*factor
                     for sign in (-1, 1) for k, factor in ((coupling, -1), (D(0), 1)))
        assert abs(direct/(2*step)-difference) < max(D("1e-35"), abs(difference)*D("1e-21"))
        samples.append({"T":float(t), "total_force":float(force), "interaction_force":float(difference),
                        "T5_times_interaction_force":float(t**5*difference)})
    assert abs(samples[-1]["T5_times_interaction_force"]/float(asymptotic)-1) < .001
    spectra = []
    for dev in cfg["device_centers"]:
        leading = 1000*dev["f_GHz"]*dev["Cx_fF"]/dev["C_fF"]
        spectra.append({"device":dev["authors"],"leading_cross_capacitance_MHz":leading,
                        "measured_MHz":dev["observed_MHz"]})
    assert cfg["device_centers"][1]["observed_MHz"]*cfg["device_centers"][1]["exchange_period_ns"] == 1000
    calibrated = spectra[1]["leading_cross_capacitance_MHz"]*spectra[0]["measured_MHz"]/spectra[0]["leading_cross_capacitance_MHz"]
    return {"normal_frequencies":[float(x) for x in modes],
            "force_of_extra_quantum":[float(-x*r) for x,r in zip(modes,rates)],
            "same_end_clocks_frequency_products":[float((1-k**2).sqrt()) for k in (coupling,D(prm["other_coupling"]))],
            "asymptotic_T5_coefficient":float(asymptotic),"thermal_scan":samples,
            "experimental_spectra":spectra,"other_device_with_first_device_factor_MHz":calibrated}


def compare(actual, stored):
    if isinstance(actual, dict):
        assert actual.keys() == stored.keys()
        for key in actual:
            compare(actual[key], stored[key])
    elif isinstance(actual, list):
        assert len(actual) == len(stored)
        for item, expected in zip(actual,stored):
            compare(item,expected)
    elif isinstance(actual,float):
        assert math.isclose(actual,stored,rel_tol=1e-11,abs_tol=1e-23), (actual,stored)
    else:
        assert actual == stored


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    with localcontext() as ctx:
        ctx.prec = 64
        result = calculate(json.loads((HERE/"inputs.json").read_bytes()))
    if args.check:
        compare(result,json.loads((HERE/"results.json").read_bytes()))
        print("3071 material spectra, generalized forces and equilibrium checks verified")
    else:
        print(json.dumps(result,indent=2))
