"""Finite separation of three calibration stations for the scalar phase in round 2652.

All polynomial time-domain calculations use rational arithmetic. A separate
12-point Gauss rule integrates the projected pair of finite source balls.
"""
import argparse
import hashlib
import json
import math
from fractions import Fraction as Q
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PI = math.pi


def rising(p, n):
    return math.prod(range(p, p+n))


def falling(p, n):
    return math.prod(range(p-n+1, p+1))


def central_spline():
    """C(z)=8 f_IrwinHall16(8-8z), on 0<z<1/8."""
    return [
        Q(8 * math.comb(15, j) * (-8)**j
          * sum((-1)**i * math.comb(16, i) * (8-i)**(15-j) for i in range(8)),
          math.factorial(15))
        for j in range(16)
    ]


def derivative(coefficients, deriv):
    return [c * falling(j, deriv)
            for j, c in enumerate(coefficients) if j >= deriv]


def pair_moments(b, degree):
    """Axis projection has density proportional to (1-x²/b²)^4 on [-b,b]."""
    single = [Q(0)] * (degree+1)
    single[0] = Q(1)
    for j in range(2, degree+1, 2):
        single[j] = single[j-2] * b**2 * Q(j-1, j+9)
    return [sum(math.comb(j, k) * single[k] * single[j-k]
                for k in range(j+1)) for j in range(degree+1)]


def exact_bar(polynomial, moments, d, t, deriv):
    """d derivative of averaged C((d+x+y)/T)."""
    value = Q(0)
    for power, coefficient in enumerate(derivative(polynomial, deriv)):
        shifted_moment = sum(math.comb(power, k) * moments[k] * d**(power-k)
                             for k in range(power+1))
        value += coefficient * shifted_moment / t**(power+deriv)
    return value


def gauss_bar(polynomial, d, b, t, deriv):
    nodes, weights = np.polynomial.legendre.leggauss(12)
    w = weights*(1-nodes**2)**4
    w = w / w.sum()
    z = (float(d) + float(b)*(nodes[:, None]+nodes[None, :]))/float(t)
    coeff = np.array([float(c) for c in derivative(polynomial, deriv)])
    integrand = np.polynomial.polynomial.polyval(z, coeff)
    return (w @ integrand @ w)/float(t)**deriv


def upper(number):
    if number == 0:
        return 0.
    step = 10**(math.floor(math.log10(abs(number)))-9)
    return float(format(math.ceil((number+abs(number)*1e-13)/step)*step,'.10g'))


def run():
    cfg = json.loads((HERE/'inputs.json').read_text(encoding='utf8'))
    main = json.loads((HERE/'results.json').read_text(encoding='utf8'))
    d0, b, a = [Q(str(cfg[name])) for name in
                ('separation', 'source_radius', 'source_length')]
    t, step = Q(256), Q(1, 50)
    eps0, eps2 = Q(1, 10**8), Q(1, 10**6)
    assert 0 < (d0-step-2*b)/t < (d0+step+2*b)/t < Q(1,8)
    spline = central_spline()
    moments = pair_moments(b, 15)
    assert moments[2] == 2*b*b/11
    c0 = spline[0]
    assert c0 == Q(main['squared_derivative_integrals_exact'][0])
    # Factoring out pi leaves all three station integrals rational.
    coef = d0**5/(12*a*a*c0)
    stations = []
    weighted_i0, weighted_i2 = [], []
    gauss_disagreement = 0.
    for d in (d0-step, d0, d0+step):
        bars = [exact_bar(spline,moments,d,t,j) for j in range(4)]
        sampled = [gauss_bar(spline,d,b,t,j) for j in range(4)]
        gauss_disagreement = max(gauss_disagreement, *(abs(x-float(y))
                                 for x,y in zip(sampled,bars)))
        i0 = coef*(bars[0]/d**3 - bars[1]/d**2)
        i2 = coef*(bars[2]/d**3 - bars[3]/d**2)
        weighted_i0.append(i0)
        weighted_i2.append(i2)
        stations.append({'distance':float(d),'I0':PI*float(i0),'I2':PI*float(i2)})
    assert gauss_disagreement < 1e-12
    minus, center, plus = weighted_i0
    finite = a*a*((plus-2*center+minus)/step**2-weighted_i2[1])
    bars = [exact_bar(spline,moments,d0,t,j) for j in range(3)]
    exact = a*a*coef*(12*bars[0]/d0**5 - 12*bars[1]/d0**4 + 4*bars[2]/d0**3)
    signed_phase = PI*float(exact-1)
    original = next(row['quadrature']['phase_signed_error_rad']
                    for row in main['rows'] if row['duration'] == t)
    assert math.isclose(signed_phase, original, rel_tol=1e-7, abs_tol=1e-10)
    # Cauchy-Schwarz after distributing up to five derivatives between
    # the two switch functions. No trajectory fit enters any derivative.
    norms = [Q(s) for s in main['squared_derivative_integrals_exact']]
    derivative_bounds = [
        math.sqrt(float(norms[j//2]*norms[(j+1)//2])) / float(t**j)
        for j in range(6)
    ]
    dmin = float(d0-step)
    def product_bound(power, extra):
        return sum(math.comb(4,j) * derivative_bounds[j+extra] * rising(power,4-j)
                   / dmin**(power+4-j) for j in range(5))
    m4 = PI*float(coef)*(product_bound(3,0)+product_bound(2,1))
    spacing_bias = float(a*a*step**2)*m4/12
    observed_bias = PI*float(finite-exact)
    assert abs(observed_bias) < spacing_bias
    instrument = float(a*a*(4*eps0/step**2+eps2))
    phase_est = PI*float(finite)
    assert abs(phase_est-PI) + spacing_bias+instrument < 0.01
    return {
        'round':2652, 'duration':int(t), 'station_spacing':float(step),
        'axis_projection_density':'normalized (1 - x^2/b^2)^4, |x|<=b',
        'C_piece':'0 < (d+x+y)/T < 1/8',
        'exact_rational_time_integral':True,
        'gauss_nodes_per_projection':12, 'gauss_agrees_with_exact_to':1e-12,
        'stations':stations,
        'exact_continuum_phase_rad':PI*float(exact),
        'three_station_phase_estimate_rad':phase_est,
        'three_station_phase_minus_pi_rad':PI*float(finite-1),
        'exact_continuum_phase_minus_pi_rad':signed_phase,
        'finite_spacing_bias_rad':observed_bias,
        'fourth_derivative_abs_upper':upper(m4),
        'finite_spacing_abs_bias_rad_upper':upper(spacing_bias),
        'per_station_I0_error_allowance':float(eps0),
        'center_I2_error_allowance':float(eps2),
        'propagated_instrument_error_rad_upper':upper(instrument),
        'total_abs_difference_to_continuum_rad_upper':upper(spacing_bias+instrument),
        'phase_distance_from_pi_upper_if_nominal_estimate_seen_rad':
            upper(abs(phase_est-PI)+spacing_bias+instrument),
        'operational_scope':(
            'Station estimates require separately calibrated finite clocks, local coupling, '
            'matching timing and repeated source preparations. No path observation in a gate trial. '
            'Instrument allowances are assumed experimental specifications.')
    }


def display_values(value):
    if isinstance(value,dict):
        return {key:display_values(v) for key,v in value.items()}
    if isinstance(value,list):
        return [display_values(v) for v in value]
    if isinstance(value,float):
        return float(format(value,'.12g'))
    return value


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    result=display_values(run())
    data=(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode('utf8')
    out=HERE/'clock_readout_results.json'
    if parser.parse_args().check:
        assert result == json.loads(out.read_text(encoding='utf8'))
    else:
        out.write_bytes(data)
    print('2652 clock PASS',hashlib.sha256(data).hexdigest()[:12])
    for key in ('three_station_phase_estimate_rad','finite_spacing_bias_rad',
                'finite_spacing_abs_bias_rad_upper','propagated_instrument_error_rad_upper',
                'phase_distance_from_pi_upper_if_nominal_estimate_seen_rad'):
        print(key,result[key])
