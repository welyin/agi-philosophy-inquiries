"""Signed A=12 spectral slopes, common exposures, and charge-odd acceptance."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def calculate():
    # All slopes are in percent per MeV. Intervals are sensitivity boxes.
    benchmark = (1.10, .17)
    measurements = [(1.30,.31),(1.24,.42)]
    low = max(x-e for x,e in measurements)
    high = min(x+e for x,e in measurements)
    d_min, d_max = benchmark[0]-benchmark[1], benchmark[0]+benchmark[1]
    min_cos = low / d_max
    assert min_cos < 1 and high > d_min
    # A four-exposure countercheck, not published data. Exchanging detectors
    # cancels arm-dependent shapes, but preserves a charge-dependent shape.
    energies = np.array([2.,5.,8.,11.])
    neg, pos = np.exp(.006*energies), np.exp(-.005*energies)
    arm_a = .5 * np.exp(.007*energies)
    arm_b = .7 * np.exp(-.009*energies)
    def read(extra):
        ratio = np.sqrt((3*neg*extra*arm_a)*(7*neg*extra*arm_b)
                        / ((5*pos*arm_b)*(2*pos*arm_a)))
        return 100*(np.log(ratio[-1])-np.log(ratio[0]))/(energies[-1]-energies[0])
    np.testing.assert_allclose(read(1.),1.10)
    np.testing.assert_allclose(read(np.exp(-.022*energies)),-1.10)
    # Same gamma width and Gamow-Teller strength, opposite interference.
    magnetic = np.array([1+0j,-1+0j])
    np.testing.assert_array_equal(abs(magnetic)**2, [1.,1.])
    return {"historical_signed_slopes_percent_per_MeV":measurements,
            "intersection_of_printed_halfwidth_boxes":[round(low,6),round(high,6)],
            "minimum_projected_amplitude_in_single_term_benchmark":round(min_cos,9),
            "largest_absolute_relative_phase_degrees_in_that_benchmark":
                round(math.degrees(math.acos(min_cos)),7),
            "minimum_common_odd_slope_to_hide_zero_percent_per_MeV":round(low,6),
            "minimum_common_odd_slope_to_hide_opposite_benchmark_percent_per_MeV":round(low+d_min,6),
            "design_cross_ratio_without_and_with_charge_odd_efficiency":
                [round(float(read(1.)),6),round(float(read(np.exp(-.022*energies))),6)]}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result=calculate()
    if parser.parse_args().check:
        archived=json.loads(Path(__file__).with_name("independent_results.json").read_bytes())
        assert json.loads(json.dumps(result)) == archived
        print("2205 verified signed mirror-spectrum benchmark, detector exchange and unconstrained current sign")
    else:
        print(json.dumps(result,indent=2))
