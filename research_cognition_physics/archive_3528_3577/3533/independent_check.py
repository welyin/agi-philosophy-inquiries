"""Static three-body material polarization from radial real-space Gauss equations."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RADII = (1.5, 3.0, 4.0, 8.0)


def radial_solution(z, edges, spacing):
    # Store w_i = 4 pi r A_i. Right hand sides correspond to positive sources 0 and 3.
    # No momentum transform or eigenvectors are needed in this solver.
    n = round(40/spacing)
    sources = np.eye(4)[:, [0, 3]]
    incidence = np.diff(np.eye(4), axis=0)
    stiffness = incidence.T @ np.diag(edges) @ incidence
    mass = np.diag(z)
    diagonal = 2*mass + spacing**2*stiffness
    w = np.zeros((n+1, 4, 2))
    w[0] = np.linalg.solve(mass, sources)
    w[n] = 1/z.sum()
    sweep = np.zeros((n, 4, 4))
    for i in range(1, n):
        pivot = diagonal - mass@sweep[i-1]
        sweep[i] = np.linalg.solve(pivot, mass)
        w[i] = sweep[i]@w[i-1]
    for i in range(n-1, 0, -1):
        w[i] += sweep[i]@w[i+1]
    # Gauss potential and its derivative with respect to source distance.
    values = {}
    for r in RADII:
        i = round(r/spacing)
        potential = w[i]/(4*math.pi*r)
        derivative = (w[i+1]-w[i-1])/(8*math.pi*r*spacing) - potential/r
        values[r] = np.array([potential, derivative])
        np.testing.assert_allclose(z@w[i], [1, 1], atol=5e-12)
    return values


def calculate():
    inp = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    z = np.array(inp["kinetic"])
    edges = inp["edge_stiffness"]
    coarse, fine, extra = [radial_solution(z, edges, h) for h in (.10, .05, .025)]
    roots, weights = np.polynomial.legendre.leggauss(8)
    roots, weights = (roots+1)/2, weights/2
    rows = []
    max_richardson_difference = 0.
    for name, material in inp["materials"].items():
        p = material["first_probability"]
        gap = material["excitation_gap"]
        i, j = material["sites"]
        h0 = gap*np.outer([math.sqrt(1-p), -math.sqrt(p)], [math.sqrt(1-p), -math.sqrt(p)])

        def lower_probability(x):
            return (1-((1-2*p)*gap+x)/math.sqrt(gap**2+2*(1-2*p)*gap*x+x*x))/2

        def curvature(x):
            return -2*p*(1-p)*gap**2/(gap**2+2*(1-2*p)*gap*x+x*x)**1.5

        for radius in RADII:
            prev = (4*fine[radius]-coarse[radius])/3
            best = (4*extra[radius]-fine[radius])/3
            max_richardson_difference = max(max_richardson_difference, float(np.max(abs(best-prev))))
            x, xp = best[:, i, :]-best[:, j, :]
            for left, right in ((0,0), (0,1), (1,1)):
                a, b = x[left], x[right]
                finite_difference = a*b*(weights@curvature(a*roots[:, None]+b*roots[None, :])@weights)
                def energy(v):
                    return np.linalg.eigvalsh(h0+np.diag(v[[i,j]]))[0]
                va, vb = best[0,:,left], best[0,:,right]
                direct = energy(va+vb)-energy(va)-energy(vb)+energy(np.zeros(4))
                assert abs(direct-finite_difference)<6e-15
                connected_force_b = -(lower_probability(a+b)-lower_probability(b))*xp[right]
                assert finite_difference*a*b < 0
                rows.append(dict(material=name, radius=radius, source_sites=[3*left,3*right],
                                 source_a_site_potential_difference=float(a),
                                 source_b_site_potential_difference=float(b),
                                 mixed_ground_energy=float(finite_difference),
                                 excess_outward_force_on_b=float(connected_force_b),
                                 ground_first_site_probability=float(lower_probability(a+b))))
    assert max_richardson_difference < 3e-6
    return dict(positive_source_charge=1, radial_boundary=40., refinements=[.10,.05,.025],
                maximum_change_in_extrapolated_potential_or_derivative=max_richardson_difference,
                results=rows)


def compare(a, b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    elif isinstance(a,(int,float)):
        assert math.isclose(a,b,rel_tol=2e-7,abs_tol=3e-17),(a,b)
    else:
        assert a==b


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result = calculate()
    target = HERE/"independent_results.json"
    if parser.parse_args().check:
        compare(result,json.loads(target.read_text(encoding="utf-8")))
        print("3533 audit: independent radial equations, unit sources, polarization force and connected energy")
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
