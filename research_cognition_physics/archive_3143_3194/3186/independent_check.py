"""Transfer a weak form-factor ratio to independent pion Compton scattering."""
import argparse
import json
import math
from pathlib import Path


def polarizability(axial, vector, decay_constant=0.0922):
    alpha = 1 / 137.035999177
    return (alpha * (axial / vector) / (8 * math.pi**2 * 0.13957039 * decay_constant**2)
            * 0.1973269804**3 * 1e4)


def shape(x, polar):
    mass, hbarc, inverse_alpha = 0.13957039, 0.1973269804, 137.035999177
    return 1 - 1.5 * mass**3 * inverse_alpha * (polar * 1e-4 / hbarc**3) * x**2 / (1 - x)


def compute():
    vector, axial, width = 0.0258, 0.0117, 0.0017
    central = polarizability(axial, vector)
    assert 2.6 < central < 2.8
    corners = [polarizability(axial - width, vector + width),
               polarizability(axial + width, vector - width)]
    assert corners[0] < central < corners[1]
    xs = [0.5, 0.8, 0.88]
    predicted = [shape(x, central) for x in xs]
    measured_fit = [shape(x, 2.0) for x in xs]
    double_ratio = predicted[-1] / predicted[0]
    muon_null = [shape(x, 0) for x in xs]
    assert muon_null == [1.0] * 3 and 0 < double_ratio < 1
    return {"weak_unrestricted_polarizability_1e4_fm3": round(central, 7),
            "weak_marginal_box_1e4_fm3": [round(v, 7) for v in corners],
            "compass_published_1e4_fm3": [2.0, 0.6, 0.7],
            "energy_fractions": xs,
            "weak_prediction_shape": [round(v, 8) for v in predicted],
            "shape_from_compass_published_fit": [round(v, 8) for v in measured_fit],
            "normalization_cancelled_088_over_050": round(double_ratio, 8),
            "normalization_cancelled_compass_fit": round(measured_fit[-1] / measured_fit[0], 8)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = compute()
    if args.check:
        assert output == json.loads(Path(__file__).with_name("independent_results.json").read_bytes())
    else:
        print(json.dumps(output, indent=2))
