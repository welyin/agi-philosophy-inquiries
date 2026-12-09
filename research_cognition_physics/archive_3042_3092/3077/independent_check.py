"""Ratio of the two projected pulsar orbits as an inertia readout."""
import argparse
import json
import math
from pathlib import Path


HERE=Path(__file__).resolve().parent


def run(_):
    # Kramer et al. 2006 projected radii and 2021 Table IV, Eq. (43) model mass loss.
    xa, xb, xb_width = 1.415032, 1.5161, .0016
    pa_days = .1022515592973
    mdot_pb = 2.9e-17   # published MODEL estimate (s/s)
    pb = pa_days*86400
    ma, mb = 1.338185,1.248868
    fraction_b = mb/(ma+mb)
    rate = -mdot_pb/(2*pb*(1-fraction_b))  # fractional inertia drift of A
    yrs = 20
    change = rate*xb*yrs*365.25*86400
    predicted = {}
    for alpha in (0.,.5,1.):
        def mu(h):
            mass=ma*(1+h)
            charge=ma*(1+alpha*h)
            return charge*mb*(1/mass+1/mb)
        step=1e-5
        # For slow isotropic mass emission h_specific is fixed and P scales as mu^-2.
        log_period_slope = -2*(math.log(mu(step))-math.log(mu(-step)))/(2*step)
        assert abs(log_period_slope+2*(alpha-fraction_b)) < 2e-10
        predicted[str(alpha)] = log_period_slope*rate*pb
        assert math.isclose(fraction_b-log_period_slope/2,alpha,abs_tol=1e-9)
    assert math.isclose(predicted["1.0"],mdot_pb,rel_tol=1e-9)
    return {"amplitude_ratio_2006_xB_over_xA":xb/xa,
            "secondary_mass_fraction":fraction_b,
            "predicted_fractional_mass_ratio_change_per_s":rate,
            "predicted_xB_difference_after_common_scale_subtraction_over_20yr_s":change,
            "historical_xB_single_fit_width_over_twenty_year_signal":xb_width/abs(change),
            "conditional_period_derivatives_s_per_s":predicted}

def verify(new, saved):
    if isinstance(new, dict):
        assert new.keys() == saved.keys()
        for key in new:
            verify(new[key], saved[key])
    elif isinstance(new, list):
        assert len(new) == len(saved)
        for x, y in zip(new, saved):
            verify(x, y)
    elif isinstance(new, float):
        assert math.isclose(new, saved, rel_tol=1e-9, abs_tol=1e-60), (new, saved)
    else:
        assert new == saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run(None)
    if args.check:
        verify(result, json.loads((HERE/"independent_results.json").read_bytes()))
        print(HERE.name, "checks passed")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
