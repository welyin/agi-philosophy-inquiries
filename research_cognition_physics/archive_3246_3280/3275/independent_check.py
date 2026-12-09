"""Independent linewidth from the full two-dimensional transverse polarization tensor."""
import argparse
import importlib.util
import itertools
import json
from math import ceil, pi, sqrt
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("axial_density", HERE.parent/"3272"/"check.py")
DM = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DM)


def frame(direction):
    axis = np.eye(3)[np.argmin(np.abs(direction))]
    transverse = axis - direction*(axis @ direction)
    transverse /= np.linalg.norm(transverse)
    return transverse, np.cross(direction, transverse)


def tensor(n, direction, w, c, params):
    """Compute all four entries without imposing tensor antisymmetry."""
    q = 2*np.arcsin(w*direction/(2*c))
    pol = frame(direction)
    k, weights = DM.full_axis(n)
    x, y = k[:, None], k[None, :]
    xy_weights = weights[:, None] * weights[None, :]
    integrals = np.zeros((2, 2), complex)
    _, t, r = params
    for z, wz in zip(k, weights):
        mid = (x, y, z)
        plus = DM.band(tuple(v + step/2 for v, step in zip(mid, q)), params)
        minus = DM.band(tuple(v - step/2 for v, step in zip(mid, q)), params)
        zero = DM.band(mid, params)
        bplus, bminus, bzero = [DM.readout(s, 2*w) for s in (plus, minus, zero)]
        velocity = [DM.mat_scale(t*np.cos(v), g) + DM.mat_scale(r*np.sin(v), DM.BETA)
                    for v, g in zip(mid, DM.ALPHA)]
        vertices = [-sum(e[i]*velocity[i] for i in range(3)) for e in pol]
        curvatures = [DM.curvature(mid, i, params) for i in range(3)]
        forward = [DM.first_order(plus, minus, v, w) for v in vertices]
        backward = [DM.first_order(minus, plus, v, w) for v in vertices]
        # Move the two outer readouts against the second vertex before tracing.
        left = [bminus @ v - v @ bplus for v in vertices]
        right = [bplus @ v - v @ bminus for v in vertices]
        for i, j in itertools.product(range(2), repeat=2):
            contact = sum(pol[i][a]*pol[j][a]*curvatures[a] for a in range(3))
            density = (DM.trace_product(left[j], forward[i])
                       + DM.trace_product(right[i], backward[j])
                       + DM.trace_product(bzero, contact @ zero[2] - zero[2] @ contact))
            integrals[i, j] += wz*np.sum(xy_weights*density)
    assert np.max(np.abs(integrals.imag)) < 1.e-12
    return integrals.real


# Each tuple gives a representative point, multiplicity and its *orbit* weight.
ORBITS = [(np.array(k, dtype=float)/np.linalg.norm(k), m)
          for k, m in [((0,0,1),6), ((1,1,0),12), ((1,1,1),8), ((1,1,3),24)]]
RULES = {7: [6/21, 12*4/105, 8*9/280, 0.],
         11: [6*4/315, 12*64/2835, 8*27/1280, 24*14641/725760]}


def double_factorial(n):
    return np.prod(range(n, 1, -2), dtype=float)


def test_sphere_rule(degree, orbit_weights):
    points, weights = [], []
    for (direction, m), weight in zip(ORBITS, orbit_weights):
        orbit = {tuple(a*b for a,b in zip(perm, sign))
                 for perm in itertools.permutations(direction)
                 for sign in itertools.product((1., -1.), repeat=3)}
        assert len(orbit) == m
        points.extend(orbit)
        weights.extend([weight/m]*m)
    coords = np.array(points).T
    for powers in itertools.product(range(degree+1), repeat=3):
        order = sum(powers)
        if order > degree:
            continue
        a, b, d = powers
        exact = (0. if any(p % 2 for p in powers) else
                 np.prod([double_factorial(p-1) for p in powers])/double_factorial(order+1))
        actual = weights @ (coords[0]**a * coords[1]**b * coords[2]**d)
        assert abs(exact-actual) < 3.e-13, (degree, powers, exact, actual)


def distinct_mode_count(side, omega, c, halfwidth, cone_degrees):
    # Exactly one representative of {q,-q}, then two distinct polarization products.
    # The narrow shell lies strictly inside the zone, far from self-inverse momenta.
    cutoff = ceil(side/pi*np.arcsin((omega+halfwidth)/(4*c)))
    assert 2*cutoff < side
    ind = np.arange(-cutoff, cutoff+1)
    q2 = (2*np.sin(pi*ind/side))**2
    y, z = ind[:, None], ind[None, :]
    # The ray components are proportional to sin(q_i); the two rays are opposite.
    ray2 = np.sin(2*pi*ind/side)**2
    cos2 = np.cos(np.deg2rad(cone_degrees))**2
    count = cone = 0
    for ix in range(cutoff+1):
        energy = 2*c*np.sqrt((2*np.sin(pi*ix/side))**2 + q2[:, None] + q2[None, :])
        one_side = (ix>0) | (y>0) | ((y==0) & (z>0))
        shell = one_side & (abs(energy-omega)<halfwidth)
        in_cones = ray2[None, :] >= cos2*(np.sin(2*pi*ix/side)**2+ray2[:, None]+ray2[None, :])
        count += np.count_nonzero(shell)
        cone += np.count_nonzero(shell & in_cones)
    return 2*int(count), 2*int(cone)


def jacobian(radius, direction):
    return 1/np.sqrt(np.prod(1-(radius*direction/2)**2))


def calc():
    data = json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8"))
    load = lambda key: json.loads((HERE/data[key]).read_text(encoding="utf-8"))
    band, fit, pole = load("band_inputs"), load("band_results"), load("pole_results")
    zero = pole["integration_orders"][data["pole_order"]]["qz_in_pi"]["0.0"]
    omega, z = zero["omega"], zero["aux_one_quantum_weight_times_N"]
    c, eta = band["photon_speed"], band["field_charge_squared_times_electric_stiffness"]
    params = (band["mass_rest_gap_half"], *fit["calibrated_hopping_and_wilson"])
    for degree, weights in RULES.items():
        test_sphere_rule(degree, weights)
    calculated = {}
    for n in data["half_axis_gauss_orders"]:
        shell_samples = []
        traces = []
        for direction, _ in ORBITS:
            pol = tensor(n, direction, omega/2, c, params)
            defects = max(abs(pol[0,0]), abs(pol[1,1]), abs(pol[0,1]+pol[1,0]))
            assert defects < 2e-12
            shell_samples.append(float(pol[0,1]))
            traces.append(jacobian(omega/(2*c), direction) * np.sum(abs(pol)**2))
        integrated = {str(deg): float(z/(16*pi*c**3)*(weights @ np.array(traces)))
                      for deg, weights in RULES.items()}
        calculated[str(n)] = {"K12_axis_face_body_113": shell_samples,
                              "four_transverse_tensor_element_tests": True,
                              "width_per_N_eta_squared_by_angular_degree": integrated}
    keys = list(calculated)
    rate = integrated["11"]
    assert abs(integrated["7"]/rate-1) < 1.e-5
    assert abs(calculated[keys[-2]]["width_per_N_eta_squared_by_angular_degree"]["11"]/rate-1) < 1.e-5
    half = data["pair_energy_bin_half_width"]
    nodes, weights = leggauss(8)
    # Density per unit volume, counting two bright polarization pairings at each unordered momentum.
    densities = []
    for e in omega + half*nodes:
        radius = e/(2*c)
        avg = sum(wt*jacobian(radius, v) for wt, (v, _) in zip(RULES[11], ORBITS))
        densities.append(radius**2*avg/(4*pi*pi*c))
    density = float(weights @ densities/2)
    boxes = {}
    for side in data["periodic_box_sides"]:
        count, cone = distinct_mode_count(side, omega, c, half, data["geometric_axial_cone_half_angle_deg"])
        actual = count/(2*half*side**3)
        boxes[str(side)] = {"distinct_bright_pairs": count, "density": actual,
                            "cone_pairs": cone, "geometric_cone_fraction": cone/count,
                            "density_over_continuum_bin_average": actual/density}
    assert abs(boxes[str(side)]["density_over_continuum_bin_average"]-1) < .01
    return {"energy_bin_averaged_continuum_bright_pair_density": density, "boxes": boxes,
            "independent_shell": calculated, "width_per_N_at_field_strength": rate*eta**2}


def close(a,b):
    if isinstance(a, list):
        return isinstance(b,list) and len(a)==len(b) and all(close(i,j) for i,j in zip(a,b))
    if isinstance(a, dict):
        return isinstance(b,dict) and a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,(int,bool)):
        return a==b
    return np.isclose(a,b,rtol=5.e-9,atol=1.e-18)


def rounded(value):
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return float(f"{value:.12g}") if isinstance(value, (float, np.floating)) else value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = rounded(calc())
    file = HERE/"independent_results.json"
    if args.check:
        assert close(report, json.loads(file.read_text(encoding="utf-8")))
        print("3275 direct polarization tensor, spherical moments and unordered pair count verified")
    else:
        file.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
