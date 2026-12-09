"""Euclidean distance certificate and direct-ray test for three sewn tetrahedral cells."""
import argparse
import itertools
import json
import math
from pathlib import Path


OUT = Path(__file__).with_name("independent_results.json")
A = 1.
L0 = A * math.sqrt(8 / 3)
RADIUS = .06
CORE = .002
FRACTION = 7 / 16
APERTURE = .02


def equilibrium(n, photon_coefficient, stiffness):
    length = L0
    for _ in range(8):
        force = n * photon_coefficient / length**2 - stiffness * (length - L0)
        length += force / (stiffness + 2 * n * photon_coefficient / length**3)
    assert abs(n * photon_coefficient / length**2 - stiffness * (length-L0)) < 1e-13
    return length


def outer_strain(length):
    # Rationalized form of sqrt(3 + 3 L^2/(8a^2)) - 2.
    normalized = 3 * (length/A)**2 / 8
    return max(0., (normalized-1) / (math.sqrt(3+normalized) + 2))


def check_distance_witness(length, eta):
    eq = (1 - eta) * A
    circ = eq / math.sqrt(3)
    vertices = [(circ*math.cos(2*j*math.pi/3), circ*math.sin(2*j*math.pi/3), 0.)
                for j in range(3)] + [(0.,0.,length/2), (0.,0.,-length/2)]
    for i,j in itertools.combinations(range(5),2):
        distance = math.dist(vertices[i], vertices[j])
        target = length if i == 3 else (eq if j < 3 else (1 + eta)*A)
        assert abs(distance - target) < 1e-14


def cone_angle(length):
    alt = math.sqrt(A*A - length**2/4 - A*A/4)
    # Midplane cuts each module in OXY, with X,Y=(alt, +/-a/2).
    assert alt > RADIUS
    sector = math.atan2(alt*A, alt*alt - A*A/4)
    return 3 * sector


def ray(theta, angular_offset):
    alpha = FRACTION*theta + angular_offset
    distance_from_shorter_lift_to_pi = math.pi - min(alpha, theta-alpha)
    admitted = []
    for k in range(-2,3):
        angle = alpha + k*theta
        if abs(angle) < math.pi:
            clearance = RADIUS * math.cos(angle/2)
            admitted.append({"winding_lift": k, "impact_radius": clearance,
               "length": 2*RADIUS*abs(math.sin(angle/2)),
               "excess_over_guard_radius": clearance - CORE})
    assert theta >= 2*math.pi - 1e-13
    return distance_from_shorter_lift_to_pi, admitted


def compute():
    rows = []
    for n in (0,1,2):
        length = equilibrium(n,.1,1.)
        theta = cone_angle(length)
        eta = outer_strain(length)
        check_distance_witness(length,eta)
        margin, rays = ray(theta,0.)
        margins, clearances, strains = [], [], []
        for g,k in itertools.product((.099,.101),(.99,1.01)):
            length_corner = equilibrium(n,g,k)
            theta_corner = cone_angle(length_corner)
            strains.append(outer_strain(length_corner))
            for offset in (-APERTURE,APERTURE):
                corner_margin, corner_rays = ray(theta_corner,offset)
                margins.append(corner_margin)
                clearances.extend(x["excess_over_guard_radius"] for x in corner_rays)
                assert len(corner_rays) == int(n<2)
        if n<2:
            assert min(clearances)>0 and min(margins)>0
        else:
            assert max(margins)<0 and not clearances
        rows.append({"occupation":n, "length":length, "total_sector_angle":theta,
                     "minimum_maximum_flat_outer_strain":eta,
                     "strain_calibration_range":[min(strains),max(strains)],
                     "direct_ray_signed_angular_margin":margin, "direct_rays":rays,
                     "angular_margin_range_with_aperture_and_calibration":[min(margins),max(margins)],
                     "minimum_core_clearance_with_aperture_and_calibration":
                         min(clearances) if clearances else None})
    return {"units":"a=kappa=1, pi*hbar*u=0.1", "transverse_radius":RADIUS,
            "resolved_core_radius":CORE,"receiver_total_angle_fraction":FRACTION,
            "angular_uncertainty_radians":APERTURE,
            "relative_stiffness_and_energy_coefficient_uncertainty":.01, "sectors":rows}


def compare(x,y):
    if isinstance(x,dict):
        assert x.keys() == y.keys()
        for key in x:
            compare(x[key],y[key])
    elif isinstance(x,list):
        assert len(x) == len(y)
        for a,b in zip(x,y):
            compare(a,b)
    elif isinstance(x,str) or x is None:
        assert x==y
    else:
        assert math.isclose(x,y,abs_tol=1e-12,rel_tol=1e-10)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    rows = compute()
    if args.check:
        compare(rows,json.loads(OUT.read_text(encoding="utf-8")))
        print("3431 independent --check passed")
    else:
        OUT.write_text(json.dumps(rows,indent=2)+"\n",encoding="utf-8")
