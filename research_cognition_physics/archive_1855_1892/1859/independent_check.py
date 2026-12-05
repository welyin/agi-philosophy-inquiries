"""Weak-field radar-clock test with six discrete source addresses and arbitrary angular weights."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def response(radius, ring):
    squared = radius**2 + ring**2
    spread = 2*radius*ring / math.sqrt(3)
    return .5*(1/math.sqrt(squared-spread) + 1/math.sqrt(squared+spread))


def addresses():
    old = json.loads((HERE.parent / "../archive_1818_1854/1828/inputs.json").read_bytes())
    corners = np.array(old["survey_vertices"])
    axes = corners[1:] - corners[0]
    axes = axes / np.linalg.norm(axes, axis=1)[:,None]
    np.testing.assert_allclose(axes @ axes.T, np.eye(3))
    return np.vstack((axes, -axes))


def run():
    ports = addresses()
    normal = ports[:3].sum(axis=0) / math.sqrt(3)
    radii, rings = [0., 1.25, 5.], [1., 3.]
    data = json.loads((HERE.parent / "1857/independent_results.json").read_bytes())
    success = data["accepted_singlet_given_four_four"]
    energy = data["work_store_gain_per_accepted_shell_relative_to_unsplit"]
    gap = data["gap_excess_in_kg_units"]
    np.testing.assert_allclose(energy, (1-data["dark_population_in_accepted_total"])*gap)
    np.testing.assert_allclose(success*energy, gap/5, rtol=2e-9, atol=0)
    # Compare every extremal angular allocation in each preparation. By linearity
    # these include all mixtures, even if the allocations at the two radii differ.
    kernels = np.array([[response(r, R) for R in rings] for r in radii])
    directional = []
    for idx, r in enumerate(radii):
        points = np.array([r*normal, -r*normal])
        one_radius = []
        for col, R in enumerate(rings):
            raw = 1/np.linalg.norm(points[:,None,:]-R*ports[None,:,:], axis=2)
            np.testing.assert_allclose(raw.mean(axis=0), np.repeat(kernels[idx,col],6), atol=1e-14)
            one_radius.append(raw[0])
        directional.append(float(np.ptp(one_radius[0])))
    signal = kernels[:,0] - kernels[:,1]
    ratio = (signal[1]-signal[2])/(signal[0]-signal[2])
    shell = np.array([1/max(r,1.)-1/max(r,3.) for r in radii])
    shell_ratio = (shell[1]-shell[2])/(shell[0]-shell[2])
    contrast = abs((shell_ratio-ratio)*(signal[0]-signal[2]))
    # Positional uncertainty on each source-to-clock displacement (clock plus source),
    # and an extra additive budget for all other endpoint sources and clock errors.
    tolerance = .001
    errors = []
    for r in radii:
        distances = [math.sqrt(r*r+R*R-2*r*R/math.sqrt(3)) for R in rings]
        errors.append(sum(tolerance/(d*(d-tolerance)) for d in distances) + .005)
    null_error = errors[1] + shell_ratio*errors[0] + (1-shell_ratio)*errors[2]
    assert 2*null_error < contrast
    return {"inputs_in_units_of_L":{"storage":rings,"clock":radii,"relative_position_error":tolerance},
            "work_per_accepted_shell_KG_units":energy,"work_per_ready_44_pair_from_success_channel_only":round(success*energy,10),
            "normalized_two_clock_rate_differences":np.round(signal,10).tolist(),
            "per_radius_one_clock_span_from_inner_addresses":np.round(directional,10).tolist(),
            "remote_reference_subtracted_ratio":round(ratio,10),"spherical_sheet_ratio":round(shell_ratio,10),
            "finite_six_address_null_against_sphere":round(contrast,10),
            "per_clock_pair_systematic_budgets":np.round(errors,10).tolist(),
            "null_error_with_one_budget":round(null_error,10),
            "margin_after_two_equal_budgets":round(contrast-2*null_error,10)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = run()
    dest = HERE / "independent_results.json"
    if parser.parse_args().check:
        assert result == json.loads(dest.read_bytes())
        print("1859 independent PASS")
    else:
        dest.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
