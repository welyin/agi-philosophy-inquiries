"""Check a spectral node, strict pair density, and six prescribed proper-time windows."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
Z = (1 + math.pi**2 / 2) * math.exp(math.pi**2 / 4)


def single(k):
    return (2 / (math.sqrt(math.pi) * Z)) * k**2 * np.exp(-k**2 - math.pi*k)


def pair(k):
    return ((k*k-1)**2 + 2) * np.exp(-k*k/2 - math.pi*k) / (4*math.sqrt(2*math.pi)*Z**2)


def run():
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    prior = json.loads((HERE / cfg["previous"]).read_text(encoding="utf8"))
    thermal = json.loads((HERE / cfg["thermal"]).read_text(encoding="utf8"))
    beta = -math.log(thermal["low_reference_ratio"]) / thermal["low_gap"]
    nodes, weights = np.polynomial.legendre.leggauss(80)
    def integrate(fn, low, high):
        return float((high-low) * np.dot(weights, fn((high+low)/2 + (high-low)*nodes/2)) / 2)
    assert abs(integrate(single, -12, 8) - 1) < 1e-11
    assert abs(integrate(pair, -16, 10) - 1) < 1e-11
    assert single(0) == 0 and pair(0) > 0
    rows = []
    for energy in prior["gaps"]:
        for factor in prior["acceleration_factors"]:
            rate = 2 * math.pi * factor / (beta * prior["hbar"])
            center = energy / (rate * prior["hbar"])
            convolved = integrate(lambda k:single(k)*single(center-k), -10, 9)
            assert abs(convolved / pair(center) - 1) < 1e-10
            assert abs(pair(-center)/pair(center)-math.exp(2*math.pi*center)) < 1e-11
            limiting = 2 * cfg["variance"] * pair(center)/rate
            core = []
            for duration in cfg["tent_half_times"]:
                half = 1/(rate*duration)
                mass = cfg["variance"] * integrate(pair, center-half, center+half)
                lower = (cfg["variance"] * 2*half * 2
                         * math.exp(-(abs(center)+half)**2/2 - math.pi*(center+half))
                         / (4*math.sqrt(2*math.pi)*Z**2))
                assert mass >= lower > 0
                core.append(float(duration*mass))
            assert abs(core[-1]/limiting - 1) < 1e-5
            rows.append({"gap":energy,"acceleration_factor":factor,"boost_frequency":center,
                         "model_T_times_core_mass":core,"model_limit":float(limiting)})
    return {"round":2792,"numerical_density_is_not_the_selected_local_field_packet":True,
            "pair_density_at_one_particle_node":float(pair(0)),"six_test_windows":rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    values=run()
    path=HERE/"results.json"
    if parser.parse_args().write:
        path.write_text(json.dumps(values,indent=2)+"\n",encoding="utf8")
    else:
        old=json.loads(path.read_text(encoding="utf8"))
        assert len(old["six_test_windows"]) == len(values["six_test_windows"])
        for left,right in zip(old["six_test_windows"],values["six_test_windows"]):
            for key in left:
                np.testing.assert_allclose(left[key],right[key],rtol=1e-10,atol=1e-18)
        np.testing.assert_allclose(old["pair_density_at_one_particle_node"],values["pair_density_at_one_particle_node"])
    print("2792: convolution, exact node and all six fixed-gap windows verified")
