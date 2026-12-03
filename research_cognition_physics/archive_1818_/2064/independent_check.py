"""Hold out the third harmonic of an independently surveyed gravitational source."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


HERE = Path(__file__).resolve().parent


def overlap(measurements, width):
    lo = max(value - width * error for value, error in measurements)
    hi = min(value + width * error for value, error in measurements)
    assert lo > 0 and hi > 0
    return lo, hi


def projected_force(theta, second, third):
    # A unit-radius rotor in a plane and a point probe four radii from the axis.
    phi = np.arange(128) * (2 * np.pi / 128)
    density = 1 + second*np.cos(2*phi) + third*np.cos(3*phi)
    assert np.all(density > 0)
    psi = theta[:, None] + phi
    return np.mean(density * (4-np.cos(psi)) / (17-8*np.cos(psi))**1.5, axis=1)


def calculate():
    # Ross et al. 2021 tables II and IV, corrected peak force in pN.
    two = [(16.59, 2.33), (19.28, .30), (19.10, .47), (19.28, .21)]
    three = [(8.79, .32), (8.98, .46), (9.12, .37), (9.01, .57), (9.15, .24)]
    g2, e2, g3, e3 = 19.16, .14, 9.06, .09
    trained = two[1][0]
    prediction = trained*g3/g2
    bounds = {}
    for width in (1, 2):
        l2, h2 = overlap(two, width)
        l3, h3 = overlap(three, width)
        bounds[str(width)] = [] if l2 > h2 or l3 > h3 else [
            l3 * (g2-width*e2) / (h2*(g3+width*e3)),
            h3 * (g2+width*e2) / (l2*(g3-width*e3))]
    angles = np.arange(96) * (2*np.pi / 96)
    harmonics = []
    for third in (0., .30):
        forces = projected_force(angles, .25, third)
        harmonics.append([2*np.mean(forces*np.cos(n*angles)) for n in (2,3)])
    assert abs(harmonics[0][0] - harmonics[1][0]) < 1e-14
    assert abs(harmonics[0][1]) < 1e-14 < harmonics[1][1]
    assert np.isclose(three[-1][0], prediction, atol=.24)
    assert bounds["2"][0] < 1 < bounds["2"][1] < 1.15
    return {"geometry_ratio_third_over_second": g3/g2, "trained_2f_pN_at_spin_7.80_Hz": trained,
            "least_common_error_scale_for_2f_frequency_independence":
                max((a-b)/(ea+eb) for a,ea in two for b,eb in two),
            "predicted_3f_pN_at_spin_9.56_Hz": prediction,
            "heldout_3f_observed_pN_and_error": list(three[-1]),
            "common_response_ratio_allowed_at_each_width": bounds,
            "almost_matched_frequency_ratio_15_51_over_15_60_Hz_normalized_to_model":
                (three[1][0]/two[1][0])/(g3/g2),
            "illustrative_ring_harmonics_in_GMm_over_radius_squared": harmonics}


def tidy(obj):
    if isinstance(obj, dict):
        return {k: tidy(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [tidy(v) for v in obj]
    return round(float(obj), 11) or 0.


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(tidy(calculate()), indent=2) + "\n").encode()
    target = HERE / "independent_results.json"
    if args.check:
        assert json.loads(target.read_bytes()) == json.loads(data)
    else:
        target.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])
