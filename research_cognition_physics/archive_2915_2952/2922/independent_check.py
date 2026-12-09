"""Independent mirror eigenfunctions and gradient responses via inward Numerov shooting."""
import argparse
from math import pi, sqrt
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / "archive_2111_2150" / "2141" / "inputs.json"


def shoot(energy, grid):
    dx = grid[1]
    scaled = dx**2 * (grid - energy) / 12
    wave = np.empty_like(grid)
    wave[-1], wave[-2] = 0., 1.
    for j in range(len(wave)-2, 0, -1):
        wave[j-1] = (2*(1 + 5*scaled[j])*wave[j] -
                     (1-scaled[j+1])*wave[j+1]) / (1-scaled[j-1])
    return wave / np.max(np.abs(wave))


def mode(n, grid):
    center = (1.5*pi*(n-.25))**(2/3)
    low, high = center-.22, center+.22
    left = np.sign(shoot(low,grid)[0])
    assert left * shoot(high,grid)[0] < 0
    for _ in range(39):
        mid = (low + high) / 2
        if left*shoot(mid,grid)[0] > 0:
            low = mid
        else:
            high = mid
    energy = (high+low)/2
    prob = shoot(energy,grid)**2
    prob /= sum(prob)
    m2 = float(prob @ grid**2)
    assert abs(m2 - 8*energy**2/15) < 2e-5
    return energy, prob, m2


def outputs(dx):
    old = json.loads(OLD.read_bytes())
    h, mass = old["planck_J_s"], old["neutron_inertial_mass_kg"]
    g, radius = old["corner_cube_g_m_s2"], 6371000.
    size = ((h/(2*pi))**2/(2*mass**2*g))**(1/3)
    grid = np.linspace(0., 40., 1+round(40/dx))
    z = size*grid
    energies, corrections, moments = {}, {}, {}
    for n in range(1, 11):
        e, prob, m2 = mode(n,grid)
        energies[n] = e
        moments[n] = m2
        # Actual spherical potential relative to the mirror is mg*z/(1+z/R).
        # Rationalize its tiny departure from mg*z before taking expectations.
        corrections[n] = float(-mass*g/h * prob @ (z*z/(radius+z)))
    def line(a,b):
        return corrections[b] - corrections[a]
    ratio = (energies[4]-energies[1])/(energies[3]-energies[1])
    high_ratio = (energies[9]-energies[2])/(energies[7]-energies[1])
    hidden = line(1,4) - ratio*line(1,3)
    high_hidden = line(2,9)-high_ratio*line(1,7)
    # Independent finite-window perturbation bound in Hz for a bounded continuation.
    max_shift = mass*g*(40*size)**2/(h*radius)
    neighbor_gap = 70.
    nearby_gap = min(energies[n+1] - energies[n] for n in range(1, 10))*mass*g*size/h
    assert nearby_gap > neighbor_gap
    return {"scale_metres":size,"delta_nu16_first_variation_Hz":line(1,6),
            "curvature_null_13_14_Hz":hidden, "curvature_null_17_29_Hz":high_hidden,
            "relative_upper_real_radius_correction_in_grid":40*size/radius,
            "spectral_window_bounded_perturbation_Hz":max_shift,
            "bounded_extension_remainder_per_level_Hz":max_shift**2/(neighbor_gap-2*max_shift),
            "published_16_line_error_over_shift":.12/abs(line(1,6)),
            "free_centroid_null_shared_width_Hz":648.2-ratio*465.0,
            "free_centroid_null_separate_widths_Hz":642.2-ratio*465.0,
            "measured_width_choice_change_Hz":6.,
            "root_ratio_14_over_13":ratio,
            "fourth_dimensionless_second_moment":moments[4]}


def run():
    fine, coarse = outputs(.005), outputs(.01)
    for key in ("delta_nu16_first_variation_Hz","curvature_null_13_14_Hz",
                "curvature_null_17_29_Hz","fourth_dimensionless_second_moment"):
        assert abs((coarse[key] - fine[key])/fine[key]) < 1e-7
    return fine


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    check = parser.parse_args().check
    results = run()
    path = HERE / "independent_results.json"
    if check:
        saved = json.loads(path.read_bytes())
        assert saved.keys() == results.keys()
        for k,v in results.items():
            assert np.isclose(v,saved[k],rtol=3e-9,atol=1e-23), k
    else:
        path.write_text(json.dumps(results,indent=2)+"\n",encoding="utf8")
