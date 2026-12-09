"""Exterior scalar stress and a finite-energy fixed-charge trial in three dimensions."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def trial_energy(q, r, mass, vev):
    return math.pi*q/r + 2*math.pi*vev**2*(r + mass*r*r + mass**2*r**3/3)


def profile(r, wall, mass, vev):
    return vev*wall/r*np.exp(-mass*(r-wall))


def quadrupole(r, wall, mass, vev):
    def poly(z):
        return 1 + 3/z + 3/z**2
    return (1+mass*wall)*profile(r, wall, mass, vev)*poly(mass*r)/poly(mass*wall)


def check(cfg):
    mu, v = cfg["neutral_mass"], cfg["vev"]
    x, w = np.polynomial.legendre.leggauss(96)
    records = []
    for q in cfg["charges"]:
        r = (math.sqrt(1+4*mu*math.sqrt(q/(2*v*v)))-1)/(2*mu)
        # Integration of actual positive tail energy; truncate at 28 decay lengths.
        nodes = r + 14*(1+x)/mu
        s = profile(nodes, r, mu, v)
        grad = -(mu+1/nodes)*s
        integrated = 14/mu*np.dot(w, 2*math.pi*nodes**2*(grad**2+mu**2*s**2))
        exact_tail = 2*math.pi*v*v*r*(1+mu*r)
        assert math.isclose(integrated, exact_tail, rel_tol=2e-12)
        center_pressure = q/(4*r**4) - mu**2*v**2/2
        outside_pressure = v*v*((mu+1/r)**2-mu**2)/2
        assert math.isclose(center_pressure, outside_pressure, rel_tol=2e-13)
        probe = r + cfg["probe_decay_lengths"]/mu
        s0 = profile(probe,r,mu,v)
        h = 2e-4/mu
        u = quadrupole(probe,r,mu,v)
        ul = quadrupole(probe-h,r,mu,v)
        ur = quadrupole(probe+h,r,mu,v)
        du = (ur-ul)/(2*h)
        ode_residual = (ur+ul-2*u)/h**2+2*du/probe-(mu*mu+6/probe**2)*u
        assert abs(ode_residual) < 3e-6
        # Differentiate the exterior stress itself at fixed areal radius.
        def stress(epsilon, cosine):
            harmonic = (3*cosine*cosine-1)/2
            val = s0 + epsilon*u*harmonic
            radial = -(mu+1/probe)*s0 + epsilon*du*harmonic
            polar = -epsilon*3*cosine*math.sqrt(1-cosine**2)*u/probe
            return (radial**2-polar**2-mu**2*val**2)/2
        eps = cfg["strain_for_difference"]
        deriv = [(stress(eps,c)-stress(-eps,c))/(2*eps) for c in (1,0)]
        assert math.isclose(deriv[0],-2*deriv[1],rel_tol=1e-9)
        # Nonlinear displacement of the boundary; O(epsilon^2) value error.
        def mismatch(e):
            rr = r*(1+e)
            return abs(profile(rr,r,mu,v)+e*quadrupole(rr,r,mu,v)-v)
        assert 3.9 < mismatch(eps)/mismatch(eps/2) < 4.1
        records.append({"Q":q,"radius":r,"energy_upper":trial_energy(q,r,mu,v),
                        "free_energy":cfg["charged_mass"]*q,"tail_energy":exact_tail,
                        "outward_pressure_at_wall":outside_pressure,
                        "probe_radius":probe,"unperturbed_radial_stress_at_probe":stress(0,1),
                        "d_radial_stress_d_epsilon_axial_equator":deriv})
    return [{k:(v if k=="Q" else [round(float(a),9) for a in v] if isinstance(v,list)
                  else round(float(v),9)) for k,v in row.items()} for row in records]


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    actual=check(json.loads((HERE/"independent_inputs.json").read_bytes()))
    out=HERE/"independent_results.json"
    if parser.parse_args().check:
        assert json.loads(out.read_bytes())==actual
        print("3308 sphere, exterior field stress and angular holdout verified")
    else:
        out.write_text(json.dumps(actual,indent=2)+"\n",encoding="utf8")
