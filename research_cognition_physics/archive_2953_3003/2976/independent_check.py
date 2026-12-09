"""Three-dimensional Maxwell audit. Units a=c=1, actual compact charge/current shape."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
C, R, D, LIGHT = 40., .05, .5, 1.
X0 = 1.34380715029048
FREQUENCIES = (.5, (1+math.sqrt(1.16))/2)


def form(k):
    # 3 j1(x)/x from the Fourier transform of a uniformly charged solid ball.
    x = k*R
    return 1 - x*x/10 + x**4/280 - x**6/15120 + x**8/1330560


def kernel(x, z, k, n):
    # Helmholtz dyadic averaged on both longitudinal paths. Their spherical
    # convolution is exactly F(k)^2 because each is outside the other's support.
    nodes, weights = np.polynomial.legendre.leggauss(n)
    dz = z + .5*D*(nodes[:, None]-nodes[None, :])
    radii = np.hypot(x, dz)
    unit_z2 = (dz/radii)**2
    kr = k*radii
    radial = np.exp(1j*kr)/radii
    second = ((2-2j*kr-kr*kr)*unit_z2 + (1j*kr-1)*(1-unit_z2))/radii**2
    return C*form(k)**2*(D*.5)**2*(weights@(-radial*(second+k*k))@weights)


def flux(x, z, omega, n):
    # Full 3D solid-angle Poynting integral, independent of the near-zone dyadic.
    k = omega/LIGHT
    cos_theta, weights = np.polynomial.legendre.leggauss(n)
    phi = 2*math.pi*np.arange(2*n)/(2*n)
    nz = cos_theta[:, None]
    nx = np.sqrt(1-nz*nz)*np.cos(phi)
    mode = D*form(k)*np.sinc(k*D*nz/(2*math.pi))
    singles = C*omega**4/(8*math.pi*LIGHT**3)*mode**2*(1-nz*nz)
    interference = np.cos(k*(nx*x+nz*z))
    def integrate(v):
        return float(2*math.pi*(weights@v.mean(axis=1)))
    p = integrate(singles)
    plus = integrate(2*singles*(1+interference))
    minus = integrate(2*singles*(1-interference))
    assert abs(plus+minus-4*p) < 1e-12*max(1,p)
    return p, plus, minus


def cone_bounds(omega):
    # A path of the same endpoint divergence is detoured sideways by ell.
    # Uniform rigorous angular bounds, without treating a zero-measure ray as a detector.
    k = omega/LIGHT
    ell, theta = .4, .03
    path_length = D+2*ell
    rmax = math.hypot(ell, D/2)
    center_ray = 2*ell*abs(math.sin(k*D/2))
    amin = max(0., center_ray-theta*path_length*(1+k*rmax))
    amax = D*math.sin(theta)
    prefactor = C*omega**4*form(k)**2/(8*math.pi*LIGHT**3)
    solid = 2*math.pi*(1-math.cos(theta))
    assert amin > amax
    return dict(half_angle=theta, sideways_detour=ell, axis_direct_current=0.,
                axis_detour= center_ray, straight_power_upper=prefactor*solid*amax**2,
                detour_power_lower=prefactor*solid*amin**2)


def compute():
    result = {}
    for name,x,z in (("AB_static_zero",X0,1.),("CB_loaded_arm",1.8,.5)):
        static = C*(2/math.hypot(x,z)-1/math.hypot(x,z+D)-1/math.hypot(x,z-D))
        assert abs(kernel(x,z,0.,48)-static)<1e-13
        row = dict(static=static,
                   minimum_source_to_receiver=math.hypot(x,max(0,abs(z)-D))-2*R,
                   maximum_source_to_receiver=math.hypot(x,abs(z)+D)+2*R)
        for omega in FREQUENCIES:
            k=omega/LIGHT
            value=kernel(x,z,k,48)
            p,plus,minus=flux(x,z,omega,48)
            assert abs(value-kernel(x,z,k,32))<1e-12
            np.testing.assert_allclose([p,plus,minus],flux(x,z,omega,32),atol=5e-13)
            assert abs((plus-minus)+2*omega*value.imag)<2e-12
            row[str(omega)] = dict(kernel_real=value.real,kernel_imag=value.imag,
                    one_radiator=p,radiated_in_phase=plus,radiated_out_of_phase=minus,
                    cross_power=plus-minus, predicted_from_near_zone=-2*omega*value.imag)
        result[name]=row
    result["same_endpoint_different_wire_cone"]={str(w):cone_bounds(w) for w in FREQUENCIES}
    return result


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key, value in a.items():
            compare(value,b[key])
    else:
        np.testing.assert_allclose(a,b,rtol=2e-12,atol=5e-13)


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--check",action="store_true")
    output=HERE/"independent_results.json"
    data=compute()
    if args.parse_args().check:
        compare(data,json.loads(output.read_text(encoding="utf8")))
        print("2976 mutual dyadic, full-sphere interference and finite angular holdout OK")
    else:
        output.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
