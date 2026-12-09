"""Check normalization, the experimental working window and an independent trap correction."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def orbital_witness(size, strength):
    # In oscillator units hbar=m=omega=1. Pad before truncating powers of position.
    dim = size + 4
    lowering = np.diag(np.sqrt(np.arange(1,dim)), k=1)
    x = (lowering + lowering.T) / math.sqrt(2)
    v2 = (x @ x / 2)[:size,:size]
    v4 = strength * np.linalg.matrix_power(x,4)[:size,:size]
    levels, waves = np.linalg.eigh(np.diag(np.arange(size) + .5) + v4)
    w = waves[:,0]
    return float(levels[0]), float(w @ v2 @ w), float(w @ v4 @ w)


def calculate():
    # Fig. 1b is an RF contact. No magnetic release correction is applied to this readout.
    rf, dc, x, dx = 2.13, .2, -.03, .10
    slopes = [(rf-dc)/(2*math.pi), (rf+dc)/(2*math.pi)]
    products = [-c*u/(4*math.pi) for c,u in itertools.product((rf-dc,rf+dc),(x-dx,x+dx))]
    # At exactly the central contact, amount of detuning needed for a .01 signal.
    threshold = .01*4*math.pi/rf
    a = orbital_witness(48,.03)
    b = orbital_witness(72,.03)
    assert np.allclose(a,b,rtol=1e-11,atol=1e-12)
    energy, v2, v4 = b
    assert abs(energy-2*v2-3*v4) < 1e-11
    # A transfer x0 to x0+h at fixed S requires the integral of C(x), not just C(x0).
    h = .05
    curvature_examples = []
    for slope in (0.,4.,-4.):
        grid = np.linspace(0,h,101)
        contacts = rf + slope*grid
        trapezoids = (contacts[:-1]+contacts[1:])/2*np.diff(grid)
        curvature_examples.append(float(-trapezoids.sum()/(2*math.pi)))
    # An exactly integrated quadratic contact saturates the symmetric-window bound.
    curvature = 3.
    def two_energies(u):
        field_contact = rf + .4*u + curvature*u*u/2
        e = .65 - (rf*u + .2*u*u + curvature*u**3/6)/(2*math.pi)
        diff = -u*field_contact/(4*math.pi)
        return np.array([(e+diff)/2,(e-diff)/2])
    dr,dv = two_energies(h)-two_energies(-h)
    bound = curvature*h**3/(3*math.pi)
    assert math.isclose(abs(dr-3*dv),bound,abs_tol=4e-15)
    return {"same_rf_cloud_slope_bounds_wrt_negative_x": slopes,
            "symmetric_window_quadratic_contact_residual":float(dr-3*dv),
            "symmetric_window_sharp_bound":bound,
            "same_rf_cloud_virial_central": -rf*x/(4*math.pi),
            "same_rf_cloud_virial_box": [min(products), max(products)],
            "absolute_x_for_point_zero_one_signal_at_central_contact":threshold,
            "finite_sweep_example_slope_0_plus4_minus4":curvature_examples,
            "quartic_single_particle_check":{"energy":energy,"mean_V2":v2,"mean_V4":v4,
                 "rest_after_subtracting_twice_whole_trap":energy-2*(v2+v4)}}


def compare(result, saved):
    if isinstance(result,dict):
        assert result.keys()==saved.keys()
        for key in result:
            compare(result[key], saved[key])
    elif isinstance(result,list):
        assert len(result)==len(saved)
        for a,b in zip(result,saved):
            compare(a,b)
    else:
        assert math.isclose(result,saved,abs_tol=2e-11), (result,saved)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    group=cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--write",action="store_true")
    group.add_argument("--check",action="store_true")
    path=HERE/"independent_results.json"
    output=calculate()
    if cli.parse_args().write:
        path.write_text(json.dumps(output,indent=2)+"\n",encoding="utf8")
    else:
        compare(output,json.loads(path.read_bytes()))
        print("2937 independent RF normalization, finite range of predictions and virial trap correction verified.")
