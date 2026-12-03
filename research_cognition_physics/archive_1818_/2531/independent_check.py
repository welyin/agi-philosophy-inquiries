"""Static traction plate and exterior slow-probe tests (energy/stress SI prefactor G/c^2)."""
from fractions import Fraction
from hashlib import sha256
from math import comb, pi
from pathlib import Path
import argparse
import json
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "independent_results.json"


def plate(active):
    center = np.array([0., 0., .8])
    normal = np.array([0., 0., 1.])
    force = 0.
    torque = np.zeros(3)
    moment2 = 0.
    trace0 = 0.
    trace1 = np.zeros(3)
    for x, weight in active:
        radius = np.array([x, 0., 0.])
        r = center + radius
        t = weight * normal
        force += weight
        torque += np.cross(radius, t)
        moment2 += weight * np.dot(radius, radius)
        trace0 += np.dot(r, t)
        trace1 += r * np.dot(r, t) - np.dot(r, r)*t/2
    m = np.cross(normal, torque)
    h = np.dot(center, normal)
    rebuilt = (h*center - .5*np.dot(center, center)*normal)*force
    rebuilt += h*m - np.dot(center, m)*normal - .5*moment2*normal
    assert np.allclose(rebuilt, trace1) and np.isclose(h*force, trace0)
    return {"force":force, "torque_y":round(torque[1], 12),
            "radial_second":round(moment2, 12), "zeroth_plate":round(trace0, 12),
            "first_plate":np.round(trace1, 12).tolist()}


def quadrature_acceleration(axis, dist, n):
    # Unit B, radius. Coordinates (paper x,z-plane rotated to x,y; normal becomes z).
    nodes, weights = np.polynomial.legendre.leggauss(n)
    radius = ((nodes + 1)/2)[:, None, None]
    wr = (weights/2)[:, None, None]
    mu = nodes[None, :, None]
    wm = weights[None, :, None]
    angle = 2*pi*np.arange(2*n)/(2*n)
    rad2 = radius**2
    x = radius*np.sqrt(1-mu**2)*np.cos(angle)
    y = radius*np.sqrt(1-mu**2)*np.sin(angle)
    z = radius*mu
    # Laplacian in transverse plane of Phi=(1-r^2)^5.
    stress_trace = -20*(1-rad2)**4 + 80*(x*x+y*y)*(1-rad2)**3
    if axis == "normal":
        sep2 = x*x + y*y + (z-dist)**2
        projected = z - dist
    else:
        sep2 = (x-dist)**2 + y*y + z*z
        projected = x - dist
    return float(np.sum(wr*wm*radius**2*(pi/n)*stress_trace*projected/sep2**1.5))


def compute():
    lo = plate([(.2, 2.)])
    hi = plate([(-.5, .6), (.5, 1.4)])
    assert lo["force"] == hi["force"] == 2.
    assert lo["torque_y"] == hi["torque_y"] == -.4
    assert abs(hi["radial_second"] - lo["radial_second"] - .42) < 1e-14
    grad_difference = -2/6**3 + 2/4**3
    coef = -.5*grad_difference
    original = json.loads((HERE.parent / "2530" / "inputs.json").read_text(encoding="utf-8"))
    ring_r = original["radius_m"] - original["radial_width_m"]/2
    half_z = original["vertical_height_m"]/2
    positions = [*original["test_heights_m"], .65]
    def axial_gradient(source_z, probe_z):
        diff2 = (source_z-probe_z)**2
        return (ring_r**2-2*diff2)/(ring_r**2+diff2)**2.5
    signed = [-.5*(axial_gradient(-half_z, z)-axial_gradient(half_z, z))
              for z in positions]
    assert signed[0] == 0 and signed[1]*signed[2] < 0
    mass_phi = 4*pi*float(sum((Fraction((-1)**i*comb(5, i), 2*i+3) for i in range(6)), Fraction()))
    assert abs(mass_phi - 1024*pi/9009) < 1e-14
    rows = {}
    for axis, distance in [("normal",3), ("normal",6), ("equator",3)]:
        exact = (6 if axis == "normal" else -3) * mass_phi / distance**4
        direct = quadrature_acceleration(axis, distance, 34)
        coarse = quadrature_acceleration(axis, distance, 22)
        assert abs(direct-exact) < 1e-12 and abs(direct-coarse) < 1e-12
        rows[f"{axis}_{distance}"] = {"exact":round(exact, 12),
                                      "volume_integral":round(direct, 12)}
    axial_to_column = -6 * mass_phi * 63/512
    assert abs(axial_to_column * (-512/63)/3**4 - rows["normal_3"]["exact"]) < 1e-11
    return {"round":2531,
            "source_inputs":"1842/proof.md, positive radius R, Phi=B(1-r^2/R^2)_+^5",
            "one_shared_plate_normal_direction": {"point_load_at_center_of_pressure":lo,
                "split_rim_load":hi, "h_for_single_cell_test":.8,
                "separate_pair_example_cell_centers_z":[-1,1], "probe_z":5,
                "coefficient_shared_M2":round(coef,12),
                "width_in_piecewise_affine_acceleration_without_G_over_c_squared":
                round(abs(coef)*.42,12)},
            "shared_midplane_in_2530_geometry":{"ring_r_m":ring_r, "cell_half_spacing_m":half_z,
                "probe_z_m":positions, "M2_coefficients_per_cubic_m":[round(y,12) for y in signed],
                "last_over_second":round(signed[2]/signed[1],12)},
            "old_prestress_external_new_observable":{
                "dimensionless_phi_integral":round(mass_phi,12),
                "half_difference_accelerations_in_G_B_over_c_squared_R":rows,
                "normal_distance_doubled_ratio":1/16,
                "equator_over_normal":-.5,
                "normal_force_per_signed_1842_column_times_R_over_D_fourth_without_G_over_c2":
                round(axial_to_column,12)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    verify = parser.parse_args().check
    body = json.dumps(compute(), ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    if verify:
        if OUT.read_text(encoding="utf-8") != body:
            raise SystemExit("2531 independent verification mismatch")
    else:
        OUT.write_text(body, encoding="utf-8")
    print("2531 independent", sha256(body.encode()).hexdigest()[:12])

