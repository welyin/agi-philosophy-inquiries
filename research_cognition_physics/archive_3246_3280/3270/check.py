"""Transverse optical pair from a confined neutral coordinate of a Wilson material."""
import argparse
import json
from math import cos, pi, sin, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


class WilsonSlope:
    def __init__(self, size, reg, radius):
        angle = 2*pi*(np.arange(size)+0.5)/size - pi
        cx, cy, cz = np.ix_(np.cos(angle), np.cos(angle), np.cos(angle))
        sx, sy, sz = 1-cx**2, 1-cy**2, 1-cz**2
        self.reg = reg
        self.radius = radius
        self.ccc = cx*cy*cz
        self.sines = sx+sy+sz
        self.cross = sx*cy*cz + sy*cx*cz + sz*cx*cy
        self.m0 = reg*(3-cx-cy-cz)

    def slope(self, phi, shape):
        b, first, second = shape
        angle = phi + first*sin(phi) + second*sin(2*phi)
        jac = 1 + first*cos(phi) + 2*second*cos(2*phi)
        mass, reg = self.radius, self.reg
        cosine = cos(angle)
        gap2 = self.sines + (b*mass*sin(angle))**2 + (self.m0+mass*cosine)**2
        det = b*mass*(self.ccc*(self.m0*cosine+mass) - reg*cosine*self.cross)
        return jac * 6*pi**2 * np.mean(det/gap2**2.5)


def elements(slope_fn, z, weights, half):
    slopes = np.array([slope_fn(half*xi) for xi in z])
    # Integral from z to 1 of the respective wavefunction products.
    def integral(a):
        return np.cos(a*z)/a

    g01 = (integral(pi/2) + integral(3*pi/2))/2
    g12 = (integral(pi/2) - integral(5*pi/2))/2
    return np.array([2*half*np.dot(weights, slopes*g) for g in [g01, g12]])


def calculate(d, mesh):
    size, nodes = mesh
    phi = d['shape_half_width_radians']
    r = 2*sin(pi/16)
    bulk = WilsonSlope(size, d['wilson_r_over_t'], r)
    z, weights = np.polynomial.legendre.leggauss(nodes)
    z, weights = (1+z)/2, weights/2
    output = {}
    for name, shape in d['curves'].items():
        def slope(x):
            return bulk.slope(x, shape)
        s0 = slope(0)
        th01, th12 = elements(slope, z, weights, phi)
        tangent = elements(lambda phi: s0, z, weights, phi)
        theta_end = phi * np.dot(weights, [slope(phi*x) for x in z])
        # Rigorous uniform bound on |theta - theta(0)| if the sign/monotonicity is
        # independently certified: more generally use measured max, not endpoint.
        area_ratio = (5*th12/(3*th01))**2
        max_arg = phi + shape[1]*sin(phi) + shape[2]*sin(2*phi)
        sine_bound = 1 if max_arg <= pi/2 else sin(max_arg)
        gap = 2*r*min(1.,shape[0])*sine_bound
        output[name] = dict(theta_prime_at_zero=s0, theta_at_plus_wall_relative=theta_end,
                            theta_01=th01, theta_12=th12, theta_01_tangent=tangent[0],
                            theta_12_tangent=tangent[1],
                            reduced_strengths=[th01**2, th12**2],
                            optical_H_ratio_squared_21_over_10_equal_filling=area_ratio,
                            proven_electronic_bandgap_lower_in_t=gap)
    return output


def run(d):
    meshes = [d[k+'_momentum_shape_mesh'] for k in ('coarse', 'middle', 'fine')]
    coarse, middle, fine = [calculate(d, mesh) for mesh in meshes]
    quantities = ['theta_prime_at_zero','theta_01','theta_12','theta_at_plus_wall_relative']
    changes = {}
    for name in fine:
        changes[name] = {q:[abs(coarse[name][q]-middle[name][q]),
                            abs(middle[name][q]-fine[name][q])] for q in quantities}
    assert abs(fine['circle']['theta_prime_at_zero'] -
               fine['tangent_matched_ellipse']['theta_prime_at_zero']) < 1e-12
    previous = json.loads((HERE/d['sources']['archive']).read_text(encoding='utf8'))
    np.testing.assert_allclose(previous['mass_t_r'],
                               [2*sin(pi/16),d['energy_unit_t'],d['wilson_r_over_t']],atol=1e-9)
    for name in ('circle', 'ellipse'):
        prior = previous['centered_profiles'][name]
        assert prior['C2'] == 1
        base = prior['grid']['64']
        assert abs(fine[name]['theta_prime_at_zero']/(2*pi)-base['charge_per_radian_at_zero']) < 2e-7
        assert abs(fine[name]['theta_at_plus_wall_relative']/(2*pi)-base['charge_open_window']) < 2e-7
    for name in fine:
        assert max(changes[name][q][1] for q in quantities) < 1e-4
    half = d['shape_half_width_radians']
    energy = d['box_energy_unit_over_t']
    mx = pi**2 / (8*half**2*energy)
    # Demonstration uses a conservative independently imposed range for the
    # measured coefficient over this arc. It is not inferred from a mesh maximum.
    max_theta = d['measured_max_abs_relative_theta_assumption']
    err = (half*d['material_slope_absolute_tolerance_demo']
           + 2*max_theta*d['wavefunction_norm_tolerance_per_state_demo'])
    for name in fine:
        row = fine[name]
        for key in ['theta_01','theta_12']:
            row[key+'_conditional_absolute_interval'] = [row[key]-err, row[key]+err]
        lo01, hi01 = row['theta_01_conditional_absolute_interval']
        lo12, hi12 = row['theta_12_conditional_absolute_interval']
        row['optical_ratio_squared_box'] = [(5*lo12/(3*hi01))**2, (5*hi12/(3*lo01))**2]
    for key in ['theta_01','theta_12']:
        assert abs(fine['circle'][key]-fine['tangent_matched_ellipse'][key]) > 2*err
    assert fine['circle']['optical_ratio_squared_box'][1] < fine['tangent_matched_ellipse']['optical_ratio_squared_box'][0]
    return dict(matched_mass_times_length_squared_in_hbar2_per_t=mx,
                mechanical_frequencies_in_t_over_hbar=[3*energy,5*energy],
                shape_uniform_error_if_calibrated=err, materials=fine, grid_changes=changes)


def close(a,b):
    if isinstance(a, dict):
        assert a.keys()==b.keys()
        for k in a:
            close(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=3e-8,atol=2e-12)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--check',action='store_true')
    args = cli.parse_args()
    result = run(json.loads((HERE/'inputs.json').read_text(encoding='utf8')))
    file = HERE/'results.json'
    if args.check:
        close(result,json.loads(file.read_text(encoding='utf8')))
        print('3270 main OK')
    else:
        file.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
