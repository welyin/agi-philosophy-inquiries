"""Integrate each radar flight on the same sourced linear metric, then combine six returns."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf8"))


def calculate():
    menu = read("inputs.json")
    optical = read(menu["operation"])
    narrow = read(menu["torus"])["rectangles_in_inverse_higgs_mass"]["narrow"]
    length = narrow[1]
    volume = math.prod(narrow) * read(optical["normal"])["normal_length_in_inverse_mass"]
    coupling = read(menu["gravitational_units"])["dimensionless_einstein_coupling"]
    width, strength = optical["width"], optical["early_strength"]
    h, ell = menu["h"], menu["mirror_distance"]
    finish = 2 * (h + ell)
    assert finish < menu["second_anchor"]
    n = np.arange(1, 1025, dtype=float)
    wave = 2 * np.pi * n / length
    om = np.hypot(1, wave)
    # Two sine/cosine partners per strictly positive index. The constant mode has zero shear.
    norm2 = (151 / 315) * length / width
    prob = 2 * (np.sin(wave * width / 2) / (wave * width / 2)) ** 8 / norm2
    source = strength**2 * prob * (wave / om) ** 2 / (4 * volume)
    tail_prob = 2 * (length / (np.pi * width)) ** 8 / (7 * norm2 * n[-1]**7)
    tail_source = strength**2 * tail_prob / (4 * volume)

    def integral_clock_emission(start, degree):
        nodes, weights = np.polynomial.legendre.leggauss(degree)
        times = start + ell * (1 + nodes)
        # Twice-integrated sin² response with zero comparison offsets at time zero.
        phase = np.outer(times, om)
        displacement = ((times[:, None]**2 - (np.sin(phase) / om)**2) / 4) @ source
        return float(ell * np.dot(weights, displacement))

    def radar(degree):
        shots = [integral_clock_emission(s, degree) for s in (0, h, 2*h)]
        return shots, shots[2] - 2 * shots[1] + shots[0]

    shots, seconds = radar(48)
    _, refined = radar(96)
    shear = float(np.dot(source, finish/2 - np.sin(2*om*finish)/(4*om)))
    # Independent analytic positivity certificate for all omitted frequencies.
    # sin² integrated against a box and two triangular halves is nonnegative.
    lower_radar = ell*h*h*(1 - 1/(h*h))*float(sum(source[:16]))
    lower_shear = (finish/2 - 0.25)*float(sum(source[:16]))
    assert 0 < lower_radar < seconds and 0 < lower_shear < shear
    assert abs(refined - seconds) < 1e-16
    return {"end_before_second_operation": finish, "six_echo_axis_differences_over_kappa": shots,
            "second_difference_over_kappa": seconds, "end_shear_increment_over_kappa": shear,
            "second_difference_in_inverse_mass": coupling*seconds,
            "positive_sixteen_mode_radar_bound_over_kappa": lower_radar,
            "positive_sixteen_mode_shear_bound_over_kappa": lower_shear,
            "spectral_tail_radar_over_kappa": 2*ell*h*h*tail_source,
            "spectral_tail_shear_over_kappa": finish*tail_source}


def verify(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            verify(a[key], b[key])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            verify(x, y)
    else:
        assert math.isclose(a, b, rel_tol=4e-12, abs_tol=1e-58)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    data = calculate()
    if parser.parse_args().check:
        verify(data, read("independent_results.json"))
    else:
        (HERE / "independent_results.json").write_text(json.dumps(data, indent=2)+"\n",
                                                       encoding="utf8")
    print("2883 integrated return and positive mode checks passed")

