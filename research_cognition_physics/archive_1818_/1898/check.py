"""Predict the oblique word's released faces from three real axial words."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
FACES = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1]])
AXIAL = {"200": 4/3, "020": 4/3, "001": 1/3}


def load(path):
    return json.loads((HERE / path).read_bytes())


def rounded(values):
    return np.round(values, decimals=10).tolist()


def mode_pairs(species, mode):
    """Return (pair multiplicity, mass, squared integer wave vector)."""
    if species == "Dirac":
        return [(1, 3, np.square(mode))]
    if species == "KG":
        return [(number, 1, np.eye(3)[axis]) for axis, number in enumerate(mode) if number]
    assert species == "vac"
    return []


def energy_force(pairs, strain, coupling=0.0):
    scale = 1 + strain
    energy, force = 0.0, np.zeros(3)
    for multiplicity, mass, k2 in pairs:
        frequency = math.sqrt(mass**2 + sum(k2 / scale**2))
        energy += 2 * multiplicity * frequency
        force += 2 * multiplicity * k2 / (scale**3 * frequency)
    if coupling:
        energy += coupling * (math.sin(strain[0]) - math.sin(strain[1]))
        force += coupling * np.array([-math.cos(strain[0]), math.cos(strain[1]), 0.])
    return energy, force


def release(pairs, inertia, duration, steps, coupling=0.0):
    s, v = np.zeros(3), np.zeros(3)
    energy0, force = energy_force(pairs, s, coupling)
    energy = energy0
    dt = duration / steps
    for _ in range(steps):
        v += dt * force / (2 * inertia)
        s += dt * v
        energy, force = energy_force(pairs, s, coupling)
        v += dt * force / (2 * inertia)
    kinetic = inertia * (v @ v) / 2
    assert abs(energy0 - energy - kinetic) < 1e-8
    return FACES @ np.log1p(s), kinetic, s, v


def combine(weights, values):
    return sum(weight * values[word] for word, weight in weights.items())


def run():
    cfg = load("inputs.json")
    old = runpy.run_path(str(HERE / cfg["catalogue"]))
    catalogue = old["catalogue"]()
    assert old["CFG"]["periodic_box_length_over_2pi"] == 1
    assert cfg["periods_in_units_of_2pi"] == [1, 1, 1]
    tested_strains = load(cfg["preset_shapes"])["length_strain_tests"]
    assert {0, 0.1}.issubset(tested_strains)
    assert cfg["prior_1882_periods_in_units_of_2pi"] == [1.1, 1, 1]
    original = load(cfg["cost_contract"])
    target = original["holdout"]
    train = original["shared_protocol_training"]
    weights = {target: 1, **{w: -a for w, a in train.items()}}
    raw_weights = {**weights, "000": -sum(weights.values())}
    assert sum(abs(v) for v in raw_weights.values()) == 12
    assert load(cfg["cost_results"])["shared_record"]["qualified_rare_word_probability"] == "7/1296"
    inertia = load(cfg["wall_contract"])["generalized_inertia_each_axis"]
    duration = cfg["short_release_local_natural_time"]
    steps = cfg["integration_steps"]
    clock_ratio = load(cfg["clock_results"])["static"]["K"]
    force, faces, catalogue_rows = {}, {}, {}
    max_speed = 0.0
    for word in raw_weights:
        species, mode, flag = catalogue[tuple(map(int, word))]
        pairs = mode_pairs(species, mode)
        energy, force[word] = energy_force(pairs, np.zeros(3))
        np.testing.assert_allclose(energy, (3-word.count("0")) * 2*math.sqrt(2), atol=1e-12)
        f, kinetic, s, v = release(pairs, inertia, duration, steps)
        check, *_ = release(pairs, inertia, duration, 2*steps)
        np.testing.assert_allclose(f, check, rtol=0, atol=2e-10)
        assert max(s) < cfg["strain_slab"]
        max_speed = max(max_speed, 2*math.pi*max(abs(v)))
        faces[word] = f
        catalogue_rows[word] = {"species": species, "mode": list(mode), "neutral_flag": flag,
                                "free_energy": round(energy, 10), "initial_force": rounded(force[word]),
                                "finite_log_areas": rounded(f), "wall_kinetic": round(kinetic, 10)}
    np.testing.assert_allclose(combine(AXIAL, force), force[target], atol=2e-14)
    force_difference = combine(raw_weights, force)
    np.testing.assert_allclose(force_difference, math.sqrt(2)/3*np.array([-11,4,7]), atol=5e-14)
    assert abs(sum(force_difference)) < 2e-14
    # Blanking commutes with any linear readout, even a non-diagonal response.
    test_response = np.array([[.92,.12,0],[-.04,1.07,.16],[.09,.03,.88]])
    np.testing.assert_allclose(test_response @ force[target],
                               combine(AXIAL,{w: test_response @ f for w,f in force.items()}))
    held_eta = np.array([1.,-1.,0.]) * cfg["competing_shear_strength"]
    competing = {**force, target: force[target]-held_eta}
    np.testing.assert_allclose(combine(AXIAL,competing)-competing[target], held_eta, atol=1e-14)
    species, mode, _ = catalogue[tuple(map(int, target))]
    alternative_faces, *_ = release(mode_pairs(species, mode), inertia, duration, 2*steps,
                                   cfg["competing_shear_strength"])
    linear_faces = FACES @ force_difference
    r = duration**2/(2*inertia)
    actual = combine(raw_weights, faces)
    linear = r * linear_faces
    # Uniform analytic bounds, not substituted from the 1882 single-axis calculation.
    a, eps = cfg["strain_slab"], cfg["unmodelled_force_l1_per_history"]
    m, lipschitz = 6/(1-a)**3, 24/(1-a)**4
    longest = duration + cfg["effective_release_time_uncertainty"]
    latest_r = longest**2/(2*inertia)
    assert latest_r*(m+eps) < a
    displacement_error = lipschitz*(m+eps)*r*r/6 + r*eps
    log_error = ((m+eps)*r)**2/(2*(1-a)**2)
    timing = (m+eps)*longest*cfg["effective_release_time_uncertainty"]/(inertia*(1-a))
    per_raw = displacement_error + log_error + timing + cfg["raw_mean_log_face_error"]
    aggregate = sum(abs(v) for v in raw_weights.values()) * per_raw
    assert max(abs(actual-linear)) < aggregate < min(abs(linear))
    one_word = r*(FACES @ force[target])
    isolated = faces[target] - combine(AXIAL, faces)
    assert max(abs(isolated)) < 6*per_raw  # coefficients include the shared blank (+2)
    assert min(abs((alternative_faces-faces[target])[1:])) > 2*6*per_raw
    return {"units": "local E_KG, hbar/E_KG; face order xy,xz,yz",
            "nominal_clock_ratio_to_lower_for_work": round(clock_ratio,10),
            "raw_weights_with_blank": raw_weights, "three_axial_training": AXIAL,
            "word_data": catalogue_rows, "signed_force_sum": rounded(force_difference),
            "signed_face_accelerations_times_inertia": rounded(linear_faces),
            "held_word_face_accelerations_times_inertia": rounded(FACES @ force[target]),
            "held_word_linear_log_areas": rounded(one_word),
            "three_axial_finite_log_area_prediction_minus_actual": rounded(-isolated),
            "signed_linear_log_areas": rounded(linear), "signed_finite_log_areas": rounded(actual),
            "finite_signed_log_volume": round(sum(actual)/2,10),
            "max_surface_speed_bound_convention_L_times_strain_rate": round(max_speed,10),
            "competing_target_face_acceleration_shift_times_inertia": rounded(-FACES @ held_eta),
            "competing_minus_free_target_log_areas": rounded(alternative_faces-faces[target]),
            "error":{"force_slab_bound":round(m,10),"force_lipschitz_bound":round(lipschitz,10),
                     "per_raw_face_about_linear":round(per_raw,10),
                     "eight_words_and_vacuum_about_linear":round(aggregate,10),
                     "three_calibrations_target_and_vacuum_about_zero":round(6*per_raw,10)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = run()
    wire = json.dumps(result, indent=2) + "\n"
    if parser.parse_args().check:
        assert result == load("results.json")
    else:
        (HERE/"results.json").write_text(wire, encoding="utf-8")
    print("1898 main", hashlib.sha256(wire.encode()).hexdigest()[:12])
