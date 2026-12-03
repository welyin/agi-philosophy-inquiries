"""Finite-duration scalar displacement and retarded phase for two conserved sources."""
import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PI = math.pi


def spline_derivative_norm(order):
    """Integrate squared polynomial pieces exactly, with y=8t-cell."""
    degree = 7 - order
    scale = Fraction(8**(order+1), math.factorial(degree))
    total = Fraction()
    for cell in range(8):
        terms = []
        for power in range(degree+1):
            delta = sum((-1)**j * math.comb(8, j) * (cell-j)**(degree-power)
                        for j in range(cell+1))
            terms.append(scale * math.comb(degree, power) * delta)
        total += sum(x*y/(8*(i+j+1)) for i,x in enumerate(terms)
                     for j,y in enumerate(terms))
    return total


def quadrature(duration, cfg, order, coef, kappa2, j0):
    d,b,beta = [cfg[key] for key in ('separation','source_radius','beta')]
    step, cutoff = cfg['quadrature_segment_width'], cfg['quadrature_cutoff_u']
    nodes, weights = np.polynomial.legendre.leggauss(order)
    u = (np.arange(0,cutoff,step)[:,None]+(1+nodes)*step/2).ravel()
    w = np.tile(weights*step/2, len(u)//order)
    t = duration
    k = u/t
    x = (1+nodes)/2
    radial_w = weights*x**2*(1-x*x)**3
    radial_w = radial_w/radial_w.sum()
    rho = np.sinc(b*k[:,None]*x[None,:]/PI) @ radial_w
    assert abs(b*b/11 - b*b*(radial_w @ x**2)/3) < 1e-13
    s = w*np.sinc(u/(16*PI))**16
    z = d*k
    ker = (1-z*z/3)*np.cos(z)+z*np.sin(z)
    ss = s*rho**2
    return {'phase_signed_error_rad': PI*(s @ (rho**2*ker-1))/j0,
            'vacuum_norm2':coef*(ss @ u**5)/t**5,
            'emitted_energy':coef*(ss @ u**6)/t**6,
            'energy_weighted_norm2':coef*(ss @ u**4)/t**4,
            'thermal_norm2':coef*(ss @ (u**5/np.tanh(beta*k/2)))/t**5,
            'monopole_thermal_norm2':kappa2*(ss @ (u/np.tanh(beta*k/2)))/(4*PI**2*t)}, [
                s @ u**m for m in (0,2,4,6)]


def run(cfg):
    d,b,a,beta,eold = [cfg[k] for k in ('separation','source_radius','source_length',
                                         'beta','old_field_mean_energy_bound')]
    assert d>2*b>0 and beta>0
    norms = [spline_derivative_norm(n) for n in range(4)]
    c0 = Fraction(8*sum((-1)**j*math.comb(16,j)*(8-j)**15 for j in range(8)),
                  math.factorial(15))
    assert norms[0]==c0
    j0,j2,j4,j6 = [PI*float(n) for n in norms]
    kappa2 = PI*4*PI*d**5/(24*a**4*float(c0))
    coef = kappa2*a**4*(8/15)/(4*PI**2)
    gamma = b*b/11
    mono_limit = kappa2*j0/(2*PI**2*beta)
    ucut = float(cfg['quadrature_cutoff_u'])
    def tail(m):
        return (16**16/(15-m))*ucut**(m-15)
    cosine, weights = np.polynomial.legendre.leggauss(16)
    assert abs(weights @ (1-cosine**2)**2/2 - 8/15)<1e-13
    assert abs(weights @ cosine**4/2 - 1/5)<1e-13
    rows = []
    for t in cfg['durations']:
        low,high = [quadrature(t,cfg,order,coef,kappa2,j0)
                    for order in cfg['quadrature_orders']]
        z,moments = high
        assert all(abs(z[k]-low[0][k])<2e-8*abs(z[k])+1e-14 for k in z)
        for p,actual,exact in zip((0,2,4,6),moments,(j0,j2,j4,j6)):
            assert abs(actual-exact)<=tail(p)+1e-12*exact
        vacuum = coef*math.sqrt(j4*j6)/t**5
        div = coef*j4/t**4
        rad = coef*j6/t**6
        thermal = vacuum+2*div/beta
        vector = 2*(math.sqrt(eold*div)+math.sqrt(eold*div+vacuum))
        coarse = PI*(11*d*d/6+b*b/3)*j2/(j0*t*t)
        lead = PI*(d*d/6-gamma)*j2/(j0*t*t)
        remainder = PI*(3*d**4/8+(2*b)**4/24+d*d*gamma/6)*j4/(j0*t**4)
        pmin,pmax=lead-remainder,lead+remainder
        mmin=max(0,mono_limit*(1-gamma*j2/(j0*t*t)))
        mmax=mono_limit+kappa2*math.sqrt(j0*j2)/(4*PI**2*t)
        assert pmin<=z['phase_signed_error_rad']<=pmax
        assert abs(z['phase_signed_error_rad'])<=coarse
        assert mmin<=z['monopole_thermal_norm2']<=mmax
        assert z['vacuum_norm2']<=vacuum and z['energy_weighted_norm2']<=div
        assert z['emitted_energy']<=rad and z['thermal_norm2']<=thermal
        z['thermal_dephasing_exponent_single_source']=z['thermal_norm2']/2
        z['monopole_thermal_log_visibility_single_source']=-z['monopole_thermal_norm2']/2
        checks={
            'phase':min(coarse,max(abs(pmin),abs(pmax)))<cfg['phase_tolerance'],
            'thermal_dephasing_all_branches':2*thermal<cfg['dephasing_tolerance'],
            'old_field_perturbation_all_branches':vector<cfg['vector_tolerance']}
        bounds={'phase_signed_error_rad_interval':[pmin,pmax],
                'phase_abs_error_rad_coarse_upper':coarse,
                'phase_leading_rad':lead,
                'phase_delta_quadrature_omitted_tail_rad_upper':
                    PI/j0*(2*tail(0)+d/t*tail(1)+d*d/(3*t*t)*tail(2)),
                'single_source_vacuum_norm2_upper':vacuum,
                'single_source_emitted_energy_upper':rad,
                'single_source_energy_weighted_norm2_upper':div,
                'single_source_thermal_norm2_upper':thermal,
                'all_branch_thermal_dephasing_exponent_upper':2*thermal,
                'all_branch_old_field_vector_distance_upper':vector,
                'monopole_thermal_norm2_interval':[mmin,mmax]}
        rows.append({'duration':t,'quadrature':z,'certificates':bounds,
                     'target_decisions_from_analytic_bounds':checks})
    assert all(rows[-1]['target_decisions_from_analytic_bounds'].values())
    return {'round':2652,'squared_derivative_integrals_exact':list(map(str,norms)),
            'J_even':[j0,j2,j4,j6],'kappa_squared':kappa2,
            'radial_second_directional_moment':gamma,
            'thermal_monopole_norm2_limit':mono_limit,
            'angular_power':{'complete':{'axis':0,'transverse':1,'mean':8/15},
                             'energy_density_only':{'axis':1,'transverse':0,'mean':1/5}},
            'rows':rows}


def outward(number, upper):
    """Print analytic bound endpoints outwards at eight significant digits."""
    if number == 0:
        return 0.
    step = 10.**(math.floor(math.log10(abs(number)))-7)
    adjusted = number + (1 if upper else -1) * abs(number)*1e-12
    units = math.ceil(adjusted/step) if upper else math.floor(adjusted/step)
    return float(format(units*step,'.8g'))


def rounded(value):
    if isinstance(value,dict):
        output = {}
        for key,item in value.items():
            if key.endswith('_interval'):
                output[key] = [outward(item[0],False),outward(item[1],True)]
            elif key.endswith('_upper'):
                output[key] = outward(item,True)
            else:
                output[key] = rounded(item)
        return output
    if isinstance(value,list):
        return [rounded(v) for v in value]
    if isinstance(value,(float,np.floating)):
        return float(format(value,'.8g'))
    return value


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    cfg=json.loads((HERE/'inputs.json').read_text(encoding='utf-8'))
    result=rounded(run(cfg))
    payload=(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode('utf8')
    target=HERE/'results.json'
    if args.check:
        assert result==json.loads(target.read_text(encoding='utf8'))
    else:
        target.write_bytes(payload)
    print('2652 PASS', hashlib.sha256(payload).hexdigest()[:12])
    for row in result['rows']:
        print(row['duration'],row['quadrature']['phase_signed_error_rad'],
              row['certificates']['all_branch_thermal_dephasing_exponent_upper'],
              row['target_decisions_from_analytic_bounds'])
