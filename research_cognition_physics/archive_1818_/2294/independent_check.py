"""Finite-aperture pressure tests, an exact optical counterexample, and two stress moments."""
import argparse
from hashlib import sha256
import json
from math import pi, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
COMPACT = .3
A, B = 3/8, 5/8
CENTER, WIDTH = (A+B)/2, (B-A)/2
AMP = 2e-5


def bump(r):
    z = (r-CENTER)/WIDTH
    if abs(z) >= 1:
        return 1., 0., 0.
    w = 1-z*z
    return (1+AMP*w**4, -8*AMP*z*w**3/WIDTH,
            8*AMP*w*w*(7*z*z-1)/WIDTH**2)


def base(r):
    f = sqrt(1-COMPACT*r*r)
    edge = sqrt(1-COMPACT)
    lapse = (3*edge-f)/2
    rho = 3*COMPACT/(8*pi)
    p = rho*(f-edge)/(3*edge-f)
    return f, lapse, rho, p


def source(r, hidden):
    # The radial coordinate r labels optical points of the reference.
    # Compute the Einstein tensor by proper radial derivatives of the actual
    # circumference radius R and lapse N, including the nonlinear terms.
    f, n, rho0, p0 = base(r)
    y, dy, ddy = bump(r) if hidden else (1., 0., 0.)
    if r == 0:
        return rho0, p0, p0, n, 1/n, 0.
    g = f*y                            # d/d(proper radial length) = g d/dr
    dg = -COMPACT*r*y/f + f*dy
    radius = r/y
    n1, n2 = COMPACT*r/(2*f), COMPACT/(2*f**3)
    log1 = n1/n-dy/y
    log2 = n2/n-(n1/n)**2-ddy/y+(dy/y)**2
    k = f*(1-r*dy/y)                    # proper radial derivative of radius
    dk = -COMPACT*r*(1-r*dy/y)/f + f*(-dy/y-r*(ddy/y-(dy/y)**2))
    rho = ((1-k*k)/radius**2 - 2*g*dk/radius)/(8*pi)
    pr = ((k*k-1)/radius**2 + 2*k*g*log1/radius)/(8*pi)
    pt = (g*g*(log2+log1**2)+g*dg*log1 + (g*dk+k*g*log1)/radius)/(8*pi)
    actual_lapse = n/y
    optical_radial = 1/(g*actual_lapse)
    optical_circumference = radius/actual_lapse
    return rho, pr, pt, actual_lapse, optical_radial, optical_circumference


def pi_difference(r):
    _, pr, pt, _, _, _ = source(r,True)
    return pr-pt


def integral(fun, a, b):
    nodes, weights = np.polynomial.legendre.leggauss(48)
    return (b-a)*sum(w*fun((a+b+x*(b-a))/2) for x,w in zip(nodes,weights))/2


def crossing(a,b):
    left = pi_difference(a)
    assert left*pi_difference(b) < 0
    for _ in range(54):
        mid=(a+b)/2
        if left*pi_difference(mid)>0:
            a=mid
        else:
            b=mid
    return (a+b)/2


def rounded(x):
    v=round(float(x),12)
    return v if v else 0.


def check():
    # Each head has nonzero radial aperture. The support misses every footprint.
    stations=[(r-.02,r+.02) for r in (.1,.3,.7,.9)]
    for left,right in stations:
        assert right < A or left > B
    sample_r=np.linspace(.01,1,201)
    for r in sample_r:
        before=source(r,False)
        after=source(r,True)
        np.testing.assert_allclose(before[4:], after[4:],rtol=0,atol=5e-15)
        if not A<r<B:
            np.testing.assert_allclose(before,after,rtol=0,atol=0)
        f=base(r)[0]
        y,dy,ddy=bump(r)
        anis=y*(f*f*ddy-COMPACT*r*dy-f*f*dy/r)/(4*pi)
        np.testing.assert_allclose(after[1]-after[2],anis,atol=1.7e-13)
    # Independent uniform bounds on the entire continuous deformed region.
    d1=2*AMP/WIDTH
    d2=8*AMP/WIDTH**2
    y_max=1+AMP
    radial_h=d2+COMPACT*B*d1
    tangent_h=d1/A
    acceleration_h=COMPACT*B*d1/(2*base(0)[1])
    density_correction=(2*y_max*(radial_h+2*tangent_h)+3*d1*d1)/(8*pi)
    pressure_correction=(2*y_max*(max(2*tangent_h,radial_h+tangent_h)+acceleration_h)+3*d1*d1)/(8*pi)
    rho_lower=base(0)[2]-density_correction
    p_lower=base(B)[3]-pressure_correction
    p_upper=y_max*y_max*base(A)[3]+pressure_correction
    assert rho_lower>p_upper and p_lower>0 and 1-B*d1>0

    def weight(r):
        return 1/(bump(r)[0]*r*base(r)[0])
    def ordering(r):
        return (base(A)[0]-base(r)[0])/COMPACT
    moments=[integral(lambda r:pi_difference(r)*weight(r),A,B),
             integral(lambda r:pi_difference(r)*weight(r)*ordering(r),A,B)]
    assert max(map(abs,moments)) < 3e-16
    roots=[crossing(.4,.5),crossing(.5,.6)]
    witness=[pi_difference(r) for r in (.4,.5,.6)]
    assert witness[0]>0>witness[1] and witness[2]>0
    # The fifth head uses the optical shell labels, not the suspect local clock.
    # N dV / dr = 4 pi (n/y) r^2 / (f y^3). The sign records work delivered.
    half_width=.025
    def remote_work_density(r):
        f,n,_,_=base(r)
        shape=(1-((r-CENTER)/half_width)**2)**2
        return 4*pi*n*r*r*shape*pi_difference(r)/(f*bump(r)[0]**4)
    work=integral(remote_work_density,CENTER-half_width,CENTER+half_width)
    assert work<0
    relative_clock=source(CENTER,True)[3]/source(CENTER,False)[3]-1
    np.testing.assert_allclose(relative_clock,-AMP/(1+AMP),atol=2e-16,rtol=0)
    return {"round":2294, "compactness_2M_over_R":COMPACT,
            "hidden_annulus_in_reference_R_units":[A,B], "bump_amplitude":AMP,
            "fixed_apertures":[[rounded(u),rounded(v)] for u,v in stations],
            "clock_shift_at_midpoint_relative_to_reference":rounded(relative_clock),
            "signed_pressure_pr_minus_pt_at_0p4_0p5_0p6":[rounded(x) for x in witness],
            "interior_pressure_sign_change_at":[rounded(x) for x in roots],
            "added_external_work_per_unit_strain_in_radius_stream_0p475_to_0p525":rounded(work),
            "two_analytic_zero_moment_checks":[rounded(x) for x in moments],
            "certified_bounds_inside_hidden_annulus":{"density_lower":rounded(rho_lower),
                  "both_pressures_lower":rounded(p_lower),"both_pressures_upper":rounded(p_upper),
                  "dominant_energy_margin_lower":rounded(rho_lower-p_upper)},
            "all_optical_rays_and_complete_stress_at_finite_apertures": "identical",
            "empirical_status":"exact dimensionless conditional solutions; no realized star, pressure survey, or trimer-sourced gravitational clock claimed"}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    opts=parser.parse_args()
    out=(json.dumps(check(),indent=2)+"\n").encode()
    path=HERE/"independent_results.json"
    if opts.check:
        if path.read_bytes()!=out:
            raise SystemExit("Changed finite-aperture pressure or hidden-clock check.")
    else:
        path.write_bytes(out)
    print("2294 independent",sha256(out).hexdigest()[:12])
