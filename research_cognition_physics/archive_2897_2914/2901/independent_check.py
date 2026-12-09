"""Finite packet Ramsey calculation, closed work storage and velocity-table controls."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def gaussian_cosine_coherence(scale, modulation, a_sigma):
    # The binomial expansion gives all Gaussian cosine moments analytically.
    order = 20
    series = 0j
    for n in range(order+1):
        moment = math.fsum(math.comb(n,l)*math.exp(-0.5*((n-2*l)*a_sigma)**2)
                           for l in range(n+1)) / 2**n
        series += (1j*modulation)**n*moment/math.factorial(n)
    residue = abs(modulation)**(order+1)/math.factorial(order+1)
    return np.exp(-1j*scale)*series, residue


def indicators(z):
    return [(1+z.real)/2, (1-z.imag)/2]


def calculate():
    # Independent replication of the preregistered geometry and material.
    old = json.loads((HERE/"../../archive_2777_2786/2782/inputs.json").read_text("utf8"))
    mass = sum(old["ground_rest_energies"])+old["gap"]
    speed, a, kappa = 3., .4, .5
    shift, sigma, tau, radius = 3., .15, 1.5, 500.
    z = 2*tau*kappa
    regular, err1 = gaussian_cosine_coherence(z, z*math.cos(a*shift), a*sigma)
    battery, err2 = gaussian_cosine_coherence(z, z, a*sigma)

    def reference(p):
        return np.hypot(mass,speed*p)

    def splitting(p):
        return kappa*(1-np.cos(a*p))

    def overlap(delta, n):
        nodes, weights = np.polynomial.hermite.hermgauss(n)
        k = math.sqrt(2)*sigma*nodes
        phases = -tau*(delta(k+shift)+delta(k-shift))
        return weights @ np.exp(1j*phases)/math.sqrt(math.pi)

    np.testing.assert_allclose(regular,overlap(splitting,80),atol=4e-15,rtol=0)
    # Telescope all pulse energy payments branch by branch. During drifts both
    # the band energy and the work weight count towards the dynamical phase.
    nodes, weights = np.polynomial.hermite.hermgauss(72)
    initial = np.sqrt(2)*sigma*nodes
    phases = []
    for is_cargo in (False,True):
        def energy(p):
            return reference(p)+int(is_cargo)*splitting(p)
        p = initial.copy()
        w = np.full_like(p,12.5)
        s = 0.
        phase = np.zeros_like(p)
        for impulse, duration in [(shift,tau),(-2*shift,tau),(shift,0.)]:
            new_s = s-impulse
            w += (energy(p)-energy(p+impulse))+(s*s-new_s*new_s)/200
            p += impulse
            s = new_s
            assert min(w) > 0
            phase += duration*(energy(p)+w+s*s/200)
        np.testing.assert_allclose(p,initial,atol=2e-15)
        np.testing.assert_allclose(w,12.5,atol=1e-13)
        phases.append(phase)
    direct_battery = weights @ np.exp(-1j*(phases[1]-phases[0]))/math.sqrt(math.pi)
    np.testing.assert_allclose(direct_battery,battery,rtol=0,atol=8e-14)

    # Finite sampling counterexample within the stated second-derivative bound.
    h, alpha, omega = .125, 5e-6, math.pi/6
    frequency = math.tau/h
    def perturb_v(p):
        return alpha*np.sin(math.pi*p/h)**2*np.sin(omega*p)
    def integral_sine(freq,p):
        return (1-np.cos(freq*p))/freq
    def other_splitting(p):
        extra = (2*integral_sine(omega,p)-integral_sine(omega+frequency,p)
                 -integral_sine(omega-frequency,p))*alpha/4
        return splitting(p)+extra
    points = np.arange(33)*h
    assert max(abs(perturb_v(points))) < 1e-30
    curvature_bound = kappa*a**3 + alpha*(frequency**2/2+frequency*omega+omega**2)
    assert curvature_bound < .04
    # The product of two cosines at high frequency requires dense integration.
    grid = np.linspace(-1.5,1.5,12001)
    density = np.exp(-.5*(grid/sigma)**2)/(math.sqrt(2*math.pi)*sigma)
    angle = -tau*(other_splitting(grid+shift)+other_splitting(grid-shift))
    altered = (grid[1]-grid[0])*sum(density*np.exp(1j*angle))
    assert 1e-6 < abs(regular-altered) < 2e-5
    velocity_slope = speed**2/mass + kappa*a*a
    position_second = 1/(4*sigma**2)+(2*tau*velocity_slope*sigma)**2
    port_miss = position_second/radius**2
    p_tail = math.erfc(1/(math.sqrt(2)*sigma))
    energy_error = 4*(2e-4 + .04*h*h/8)
    phase_table_error = 2*tau*energy_error + 2*p_tail
    window = 2*tau+.002
    # Analytic strip y=1 on the nominal infinite-force trajectory bounds
    # the Duhamel correction for clipping the spatial actuator at |X|=500.
    clip_error = (24*math.sqrt(2)/math.e * math.exp(
        -radius + 1/(4*sigma**2) + window*(speed+kappa*math.sinh(a))))
    return {"main_coherence":[regular.real,regular.imag], "ramsey_probabilities":indicators(regular),
            "compensated_coherence":[battery.real,battery.imag],
            "compensated_probabilities":indicators(battery),
            "absolute_probability_gaps":np.abs(np.subtract(indicators(battery),indicators(regular))).tolist(),
            "analytic_series_truncation":max(err1,err2),"ordinary_speed_bound":speed+kappa*a,
            "spatial_second_moment_bound":position_second,"port_loss_bound_each":port_miss,
            "calibration_tail":p_tail, "coherence_error_from_speed_table_upper":phase_table_error,
            "finite_actuator_clipping_norm_bound":clip_error,
            "modified_curvature_bound":curvature_bound,
            "finite_grid_coherence_difference":abs(regular-altered)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    actual = calculate()
    if parser.parse_args().check:
        expected = json.loads((HERE/"independent_results.json").read_text("utf8"))
        assert expected.keys() == actual.keys()
        for key,val in actual.items():
            np.testing.assert_allclose(val,expected[key],rtol=1e-9,atol=2e-15)
        print("2901 independent finite wave packet, pulse work and grid checks passed")
    else:
        print(json.dumps(actual,indent=2,allow_nan=False))
