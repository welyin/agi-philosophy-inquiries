"""Earth-term scalar-null timing combinations at measured pulsar positions."""
import argparse
import json
from pathlib import Path

import numpy as np

# Arzoumanian et al. 2018, arXiv:1801.01837, table 3 (ecliptic degrees).
GROUPS = [
    [('J0030+0451', 8.910354709, 1.4456968),
     ('J0613-0200', 93.79900756, -25.40713682),
     ('J1012+5307', 133.36109736, 38.75531470),
     ('J1600-3053', 244.347677844, -10.07183903),
     ('J1909-3744', 284.220854447, -15.15551279)],
    [('J0023+0923', 9.07039380, 6.30910853),
     ('J0931-1902', 152.37696636, -31.77672320),
     ('J0740+6620', 103.75913772, 44.10249786),
     ('J1614-2230', 245.788293268, -1.2568039),
     ('J2145-0750', 326.02461737, 5.3130542)]
]


def construct(group):
    lon, lat = np.deg2rad(np.array([[a, b] for _, a, b in group]).T)
    sight = np.array([np.cos(lon)*np.cos(lat), np.sin(lon)*np.cos(lat), np.sin(lat)]).T
    design = np.column_stack([np.ones(len(sight)),sight])
    _, singular, vh = np.linalg.svd(design.T,full_matrices=True)
    assert singular[-1]>.1
    weights = vh[-1]*np.sign(vh[-1,0])
    assert np.max(np.abs(weights@design)) < 2e-15
    return sight, weights


def projected_antenna(sight, weights, direction, north, east):
    u = sight @ north.T
    v = sight @ east.T
    mu = sight @ direction.T
    denominator = 1.+mu
    return weights @ ((u*u-v*v)/(2*denominator)), weights @ (u*v/denominator)


def sky_integral(sight_a, wa, sight_b, wb):
    # Independent direct numerical integral of both transverse tensor antennas.
    z, quadrature = np.polynomial.legendre.leggauss(100)
    az = 2*np.pi*(np.arange(288)+.286)/288
    ca, sa = np.cos(az), np.sin(az)
    east = np.stack([-sa,ca,np.zeros_like(sa)],axis=1)
    answer = 0.
    for mu, coefficient in zip(z,quadrature):
        s = np.sqrt(1-mu*mu)
        direction = np.stack([s*ca,s*sa,mu*np.ones_like(sa)],axis=1)
        north = np.stack([mu*ca,mu*sa,-s*np.ones_like(sa)],axis=1)
        ap, ax = projected_antenna(sight_a,wa,direction,north,east)
        bp, bx = projected_antenna(sight_b,wb,direction,north,east)
        answer += coefficient*np.mean(ap*bp+ax*bx)
    return 1.5*answer/2


def hd(mu):
    x = np.maximum((1.-mu)/2.,0.)
    return .5-.25*x+1.5*x*np.log(np.maximum(x,1e-300))


def compute():
    a, wa = construct(GROUPS[0])
    b, wb = construct(GROUPS[1])
    dots = np.clip(a @ b.T,-1.,1.)
    cross = wa @ hd(dots) @ wb
    st = wa @ ((3.+dots)/8.) @ wb
    integral = sky_integral(a,wa,b,wb)
    assert abs(st)<1e-14 and abs(integral-cross)<.0008 and abs(cross)>.03
    va = wa @ hd(a@a.T) @ wa
    vb = wb @ hd(b@b.T) @ wb
    # Worst-case scalar Earth leakage for each direction fitted 1 arcsec off.
    groups = {}
    for group, weights in zip(GROUPS,[wa,wb]):
        groups[group[0][0]] = {
            'weights': {line[0]: round(float(w),9) for line,w in zip(group,weights)},
            'max_scalar_antenna_if_each_direction_off_by_one_arcsec':
                round(float(np.sin(np.deg2rad(1./3600)/2)*np.abs(weights).sum()),12)}
    return {'groups': groups, 'cross_ST_earth': 0,
            'cross_HD_earth': round(float(cross),9),
            'cross_HD_direct_sky_quadrature': round(float(integral),9),
            'earth_tensor_correlation_coefficient':round(float(cross/np.sqrt(va*vb)),9),
            'minimum_between_group_pair_angle_deg': round(float(np.rad2deg(np.arccos(np.max(dots)))),7),
            'paper_HD_ST_Bayes_factor':2.2, 'paper_ST_CURN_Bayes_factor':90,
            'product_check':2.2*90,'paper_HD_CURN_approx':200,
            'restricted_harmonic_fit_quadrupole_68_percent':
                 [round(.3125*x,6) for x in (1.088-.45,1.088,1.088+.32)]}


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    path = Path(__file__).with_name('independent_results.json')
    result = compute()
    if args.check:
        assert json.loads(path.read_text(encoding='utf-8')) == result
        print('3128 independent: measured ten-pulsar geometry, two scalar nulls and tensor overlap checked')
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')

