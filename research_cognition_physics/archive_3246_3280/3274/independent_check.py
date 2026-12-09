"""Independent apparatus-level test of the hydrogenic 2E1 polarization tensor."""
from pathlib import Path
import argparse
import json
from math import cos, hypot, isclose, pi, radians, sin, sqrt

import numpy as np
from numpy.polynomial.legendre import leggauss

HERE = Path(__file__).resolve().parent


def ray_analyzers(half_angle, nominal_axis, arm_sign):
    """Solid-angle averages of ray-transported axes on an ideal collimating lens."""
    nodes, weights = leggauss(8)
    angles = 2*pi*np.arange(32)/32
    avg = np.zeros((3, 3))
    open_avg = np.zeros((3, 3))
    for u, w in zip(nodes, weights):
        mu = 1 - (1-u)*(1-cos(half_angle))/2
        sine = sqrt(1-mu*mu)
        for phi in angles:
            rho = np.array([cos(phi), sin(phi), 0.])
            axis = np.array([cos(nominal_axis), sin(nominal_axis), 0.])
            normal = np.array([0., 0., arm_sign])
            ray = mu*normal + sine*rho
            polarized = axis + np.dot(rho, axis)*((mu-1)*rho - sine*normal)
            assert abs(np.dot(ray, polarized)) < 1.e-12
            avg += w*np.outer(polarized, polarized)/(2*len(angles))
            open_avg += w*(np.eye(3) - np.outer(ray, ray))/(2*len(angles))
    return avg, open_avg


def coincidence(angle_deg, half_angle, tmax, tmin):
    first, open_a = ray_analyzers(half_angle, 0., +1)
    second, open_b = ray_analyzers(half_angle, radians(angle_deg), -1)
    first = tmin*open_a + (tmax-tmin)*first
    second = tmin*open_b + (tmax-tmin)*second
    return float(np.trace(first@second)/np.trace(open_a@open_b))


def calc():
    inputs = json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8"))
    cone = radians(inputs["lens_half_angle_deg"])
    tmax, smax = inputs["parallel_transmission"]
    tmin, smin = inputs["orthogonal_transmission"]
    rates = {str(a): coincidence(a, cone, tmax, tmin) for a in (0, 22.5, 45, 67.5, 90)}
    geom = 2*(coincidence(0, cone, 1, 0) - coincidence(90, cone, 1, 0))
    contrast = rates["22.5"] - rates["67.5"]
    assert isclose(contrast, geom*(tmax-tmin)**2/sqrt(8), rel_tol=1.e-12)
    assert abs(coincidence(0, 0., 1, 0) - 0.5) < 1.e-12
    assert abs(coincidence(90, 0., 1, 0)) < 1.e-12
    uncertainty = 2*contrast*hypot(smax, smin)/(tmax-tmin)
    observed, sigma = inputs["published_thesis_contrast_magnitude_22_5_minus_67_5"]
    endpoints = {}
    for angle in (0, 90):
        sample = [(y, 1/s**2) for run, a, y, s in inputs["endpoint_runs"] if a == angle]
        weights = sum(w for y, w in sample)
        endpoints[str(angle)] = [sum(w*y for y, w in sample)/weights, 1/sqrt(weights)]
    bright, db = endpoints["0"]
    dark, dd = endpoints["90"]
    return {"geometry_modulation": geom, "coincidences_relative_to_open": rates,
            "signed_contrast": contrast, "transmission_calibration_sigma": uncertainty,
            "difference_in_combined_sigma": (contrast-observed)/hypot(sigma, uncertainty),
            "endpoint_rates_per_hour_with_stat_errors": endpoints,
            "observed_dark_over_bright": dark/bright,
            "observed_dark_over_bright_stat_sigma": hypot(dd/bright, dark*db/bright**2),
            "predicted_dark_over_bright": rates["90"]/rates["0"]}


def compare(new, saved):
    if isinstance(new, dict):
        return (isinstance(saved, dict) and new.keys() == saved.keys()
                and all(compare(v, saved[k]) for k, v in new.items()))
    if isinstance(new, list):
        return len(new) == len(saved) and all(compare(x, y) for x, y in zip(new, saved))
    return isclose(new, saved, rel_tol=1.e-10, abs_tol=1.e-12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calc()
    path = HERE/"independent_results.json"
    if args.check:
        assert compare(result, json.loads(path.read_text(encoding="utf-8")))
        print("3274 deuterium apparatus angular and polarization test verified")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
