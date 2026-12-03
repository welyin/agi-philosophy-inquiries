"""Finite timelike layer: measure loads from the incidence-corrected optical jump."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def response(velocities, transverse, chi=0.0, side=1):
    """Unit observer frequency in lab. 'transverse' and incidence sign are in layer frame."""
    t = np.asarray(transverse, dtype=float)
    mu = side * math.sqrt(1-t@t)
    time = math.cosh(chi) + math.sinh(chi)*mu
    return np.mean((1-velocities @ t)**2)/(abs(mu)*time)


def test():
    u = 0.5
    size = 40
    ystream = np.array([(0,u)]*20+[(0,-u)]*20)
    xstream = np.array([(u,0)]*23+[(-u,0)]*17)
    diagonal = np.array([1,1])/math.sqrt(2)
    other = np.array([1,-1])/math.sqrt(2)
    cross1 = np.vstack((np.tile(u*diagonal,(20,1)),np.tile(-u*diagonal,(20,1))))
    cross2 = np.vstack((np.tile(u*other,(20,1)),np.tile(-u*other,(20,1))))
    for case in (ystream,xstream,cross1,cross2):
        assert len(case) == size
        np.testing.assert_allclose(np.linalg.norm(case,axis=1),u)
        # Root energy, all rest masses, and total number are identical.
        for chi in (-0.4, 0, 0.55):
            for side in (-1, 1):
                np.testing.assert_allclose(response(case,[0,0],chi,side), math.exp(-side*chi))
                t = np.array([0.6,0])
                mu = side*0.8
                w = 1/(math.cosh(chi)+math.sinh(chi)*mu)
                tx_lab = t*w
                nz = (math.sinh(chi)+math.cosh(chi)*mu)*w
                kn = math.cosh(chi)*nz-math.sinh(chi)
                omega = math.cosh(chi)-math.sinh(chi)*nz
                lab = np.mean((omega-case@tx_lab)**2)/abs(kn)
                np.testing.assert_allclose(lab,response(case,t,chi,side))
    first = [[response(v,[sign*0.6,0]) for sign in (1,-1)]
             for v in (ystream,xstream)]
    np.testing.assert_allclose(first,[[1.25,1.25],[1.25,1.475]])
    second = [[response(v,t) for t in ([0.6,0],[0,0.6],0.6*diagonal)]
              for v in (cross1,cross2)]
    np.testing.assert_allclose(second,[[1.30625,1.30625,1.3625],
                                        [1.30625,1.30625,1.25]])
    stresses = [v.T@v/size for v in (cross1,cross2)]
    wall = [float(diagonal@p@diagonal) for p in stresses]
    np.testing.assert_allclose(wall,[0.25,0],atol=1e-15)
    basis = [np.asarray(t) for t in ([.6,0],[-.6,0],[0,.6],[0,-.6],.6*diagonal)]
    design = np.array([[-2*x,-2*y,x*x,2*x*y,y*y] for x,y in basis])
    assert np.linalg.matrix_rank(design) == 5
    for v in (ystream,xstream,cross1,cross2):
        y = np.array([.8*response(v,t)-1 for t in basis])
        m, p = v.mean(axis=0), v.T@v/size
        np.testing.assert_allclose(np.linalg.solve(design,y),
                                   [*m,p[0,0],p[0,1],p[1,1]],atol=1e-14)
    return {"c_is_one": True, "equal_mass_particles_per_patch":size,
            "speed_of_each_in_layer_frame":u,
            "common_radial_jumps_in_rest_frame_over_kappa_sigma":[1,1],
            "asymmetric_source_pos_neg_oblique":np.round(first,10).tolist(),
            "zero_net_momentum_sources_oblique_x_y_diagonal":np.round(second,10).tolist(),
            "diagonal_wall_pressures_over_sigma":np.round(wall,10).tolist(),
            "absolute_five_ray_design_rank":int(np.linalg.matrix_rank(design)),
            "light_crossing_proper_thickness_at_incidence_0.8_vs_normal":1.25}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    options = parser.parse_args()
    report = json.dumps(test(),sort_keys=True,indent=2)+"\n"
    dest = Path(__file__).with_name("independent_results.json")
    if options.check:
        if dest.read_text(encoding="utf-8") != report:
            raise SystemExit("2500 independent results differ")
    else:
        with dest.open("w",encoding="utf-8",newline="\n") as handle:
            handle.write(report)
    print("2500 independent",hashlib.sha256(report.encode("utf-8")).hexdigest()[:12])
