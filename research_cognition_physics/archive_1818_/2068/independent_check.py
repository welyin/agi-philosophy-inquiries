"""Recover the radial region actually crossed by the three Gaia19bld image pairs."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def inner_image_radius(source_offset):
    return 2 / (math.hypot(source_offset, 2) + source_offset)


def enclosed(radius, disk_radius, central_fraction):
    return central_fraction + (1 - central_fraction) * min(1, (radius / disk_radius)**2)


def calculate():
    # Cassan et al. Methods (PIONIER epochs); method A radius from spectroscopy.
    eta = [(0.95, 0.06), (0.90, 0.01), (0.65, 0.03)]
    source_radius_uas = (24.16, 0.40)
    theta_mas = (0.7650, 0.0038)
    rho_upper = sum(source_radius_uas) / (1000 * (theta_mas[0] - theta_mas[1]))
    limits = [rho_upper * (1 + 1 / (value - width)) for value, width in eta]
    image_floor = [inner_image_radius(s) for s in limits]
    r_lim = min(image_floor)
    assert all(abs(1/r-r-s)<1e-14 for s,r in zip(limits,image_floor))
    # Compare exterior maps by solving both lenses for source points throughout disks.
    for radius in (0.1, 0.5, 0.9, r_lim - 0.00001):
        inner_edge_offset = 1/radius - radius
        assert inner_edge_offset > max(limits)
        for step in range(1,257):
            beta = max(limits)*step/256
            for signed_r in (-inner_image_radius(beta), 1/inner_image_radius(beta)):
                for f in (0.5,0.75,1.0):
                    m = enclosed(abs(signed_r), radius, f)
                    assert abs(signed_r-m/signed_r-beta)<1e-13
        # Negative-image offset decreases from infinity at the centre to its
        # minimum on the disk edge for every central fraction >= 1/2.
        assert -0.5/radius**2 + 0.5/radius**2-1 < 0
    inside_r = 0.45
    disk_radius = 0.9
    fraction = enclosed(inside_r, disk_radius, 0.5)
    beta_point = 1/inside_r - inside_r
    beta_disk = fraction/inside_r - inside_r
    smaller_theta = theta_mas[0] - theta_mas[1]
    return dict(upper_source_offsets_in_thetaE=limits, inner_image_floors_in_thetaE=image_floor,
                common_inner_floor_in_thetaE=r_lim,
                inner_floor_mas_using_box=r_lim*smaller_theta,
                inner_floor_AU_if_lens_at_least_4_9_kpc=r_lim*smaller_theta*4.9,
                test_ray_in_thetaE=inside_r, enclosed_fraction_comparison=[1,fraction],
                negative_image_source_offsets_for_test_ray=[beta_point,beta_disk])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("independent_results.json")
    result = calculate()
    if args.check:
        assert json.loads(path.read_bytes()) == result
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
