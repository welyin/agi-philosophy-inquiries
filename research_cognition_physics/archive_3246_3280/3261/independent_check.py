"""Conditional cascade coherence and transmission of a finite spectral window."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def projected_lines(width, split, linewidth):
    # Gauss quadrature on subintervals to resolve both radiative poles.
    nodes, weights = np.polynomial.legendre.leggauss(24)
    edges = np.linspace(-width / 2, width / 2, 101)
    centers = (edges[:-1] + edges[1:]) / 2
    half = width / 200
    energy = centers[:, None] + nodes * half
    a = 1 / (energy - split / 2 + 0.5j * linewidth)
    b = 1 / (energy + split / 2 + 0.5j * linewidth)
    measures = weights * half
    total = np.sum((abs(a)**2 + abs(b)**2) * measures)
    overlap = np.sum(a.conj() * b * measures)
    trans = float(total * linewidth / (4 * np.pi))
    analytic = (np.arctan((width - split) / linewidth)
                + np.arctan((width + split) / linewidth)) / np.pi
    assert abs(trans - analytic) < 2e-12
    return [float(abs(overlap) / total), trans]


def calculation():
    given = json.loads((HERE / "independent_inputs.json").read_bytes())
    line = given["linewidth_ueV"]
    split = given["split_ueV"]
    result = {}
    for window in given["windows_ueV"]:
        peak, accepted = projected_lines(window, split, line)
        probes = [[s, w, *projected_lines(window, s, w)]
                  for s in (24, 27, 30) for w in (1.2, 1.6, 2.0)]
        result[str(window)] = {"predicted_off_diagonal_modulus": peak,
                                "accepted_fraction_of_ideal_cascades": accepted,
                                "nine_split_width_sensitivity_cases": probes}
    obs, err = given["narrow_coherence_modulus"]
    assert result["25"]["accepted_fraction_of_ideal_cascades"] < .25
    assert result["200"]["accepted_fraction_of_ideal_cascades"] > .99
    assert abs(result["25"]["predicted_off_diagonal_modulus"] - obs) < 2 * err
    result["minimum_material_record_overlap_central_and_minus_one_quoted_error"] = [
        2 * obs, 2 * (obs - err)]
    return result


def check(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            check(actual[key], saved[key])
    else:
        np.testing.assert_allclose(actual, saved, rtol=2e-10, atol=2e-12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    data = calculation()
    target = HERE / "independent_results.json"
    if parser.parse_args().check:
        check(data, json.loads(target.read_bytes()))
    else:
        target.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    print("3261 independent: normalized spectral overlap and collected fraction")
