"""Compare two tidal measurements on a moving neutral load, with a timing window."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
RADIUS = 80.
WIDTH = 10.
HALF_DURATION = 2.


def density_shape(z):
    return np.where(abs(z) < 1, 15*(1-z*z)**2/(16*WIDTH), 0.)


def mass_fraction(z):
    s = np.clip(z, -1., 1.)
    return 0.5 + 15./16.*(s - 2*s**3/3 + s**5/5)


def compare(energy, mass):
    # Each outward ray carries one particle; use energy per particle for its velocity.
    v2 = 1 - (mass/energy)**2
    speed = math.sqrt(v2)
    r = RADIUS
    def matter(radius, time):
        z = (radius-RADIUS-speed*time)/WIDTH
        return mass_fraction(z), density_shape(z)/(4*np.pi*radius**2)
    def potential_gradient(radius, time):
        m, rho = matter(radius, time)
        return m/radius**2 + 4*np.pi*radius*v2*rho
    def spatial_potential(radius, time):
        return matter(radius, time)[0]/radius
    def radial_from_metric(time, step):
        h = step
        return ((potential_gradient(r+h, time)-potential_gradient(r-h, time))/(2*h)
                -(spatial_potential(r,time+h)-2*spatial_potential(r,time)
                  +spatial_potential(r,time-h))/h**2)
    y, weights = np.polynomial.legendre.leggauss(12)
    time = y*HALF_DURATION
    m, rho = matter(r, time)
    spatial = 2*m
    radial = -spatial + 4*np.pi*r**3*rho*(1-v2)
    independent = radial_from_metric(time, 0.005)*r**3
    assert max(abs(independent-radial)) < .00002
    eta = HALF_DURATION*speed/WIDTH
    factor = 1-2*eta**2/3+eta**4/5
    exact = -1+(1-v2)*r*15/(16*WIDTH)*factor
    assert np.isclose(weights @ spatial/2, 1.) and np.isclose(weights @ radial/2, exact)
    points = np.array([-2., 0., 2.])
    dh = .0001
    delta_m = (matter(r, points+dh)[0] - matter(r, points-dh)[0])/(2*dh)
    radial_flux = 4*np.pi*r*r*speed*matter(r,points)[1]
    assert max(abs(delta_m + radial_flux)) < 1e-9
    return dict(speed_squared=round(v2,10), normalized_spatial_section=1.,
                normalized_radial_tide=round(exact,8),
                weak_metric_difference_check=round(float(weights @ independent /2),5))


def run():
    asset = json.loads((HERE/"../1904/results.json").read_bytes())
    low, _, high = asset["field_pair_energies_in_EKG"]
    rows = [compare(energy/6, 1.) for energy in (low,high)]
    assert rows[0]["normalized_radial_tide"] > 2.6 and rows[1]["normalized_radial_tide"] < -.5
    # Independent contraction on an arbitrary algebraic curvature with arbitrary six sections.
    a,b,c,d,e,f = np.array([.4,-.1,.2,.3,-.05,-.07])
    ricci = np.array([a+b+c,-a+d+e,-b+d+f,-c+e+f])
    metric = np.array([-1.,1.,1.,1.])
    stress = ricci-metric*(metric @ ricci)/2
    assert np.isclose(a+f, np.array([1.,-1.,1.,1.]) @ stress/2)
    return dict(radius=RADIUS, width=WIDTH, half_read_time=HALF_DURATION,
                unit="signed curvature times r^3/(G times total packet energy)", two_beams=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = run()
    output = HERE/"independent_results.json"
    if args.check:
        assert data == json.loads(output.read_bytes())
    else:
        output.write_text(json.dumps(data, indent=2)+"\n",encoding="utf8")
    print("1908 independent: dynamical constraint, local stress and finite-time tides checked")
