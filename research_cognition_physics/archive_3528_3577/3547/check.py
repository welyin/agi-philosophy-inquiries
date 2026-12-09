"""Bound-state spectrum, internal geometry, two-cluster displacement, and finite-time readout."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def form(n, q, c):
    return math.prod(1 / (1 + (q / (n*c*j))**2) for j in range(1, n))


def gap_average(n, q, c):
    gaps = np.arange(1, n)
    rates = c * gaps * (n - gaps)
    out = []
    for j in range(n):
        coefficients = np.where(gaps <= j, gaps/n, -(n-gaps)/n)
        out.append(np.prod(rates / (rates - 1j*q*coefficients)))
    return np.mean(out)


def pole_factor(u, n, s, c):
    rapidities = lambda k: .5j*c*(np.arange(k)*2+1-k)
    delta = u + rapidities(n)[:, None] - rapidities(s)[None, :]
    return np.prod((delta + 1j*c) / (delta - 1j*c))


def prediction():
    inputs = json.loads((HERE/'inputs.json').read_bytes())
    hbar = inputs['hbar']
    cal = inputs['dimer_translation']
    m = cal['momentum']**2 / (4*cal['kinetic_energy'])
    c = 2 * math.sqrt(m * inputs['dimer_binding']) / hbar
    q = inputs['q']
    def binding(n):
        return hbar**2*c**2*n*(n*n-1)/(24*m)
    rows = []
    for n in inputs['cluster_sizes']:
        harmonics = np.arange(1, n)
        radius2 = 2 * np.sum(harmonics**-2.) / (n*c)**2
        value = form(n, q, c)
        assert abs(gap_average(n,q,c) - value) < 1e-12
        assert abs(2*(1-gap_average(n,1e-3,c)).real / 1e-6-radius2) < 3e-7
        rows.append(dict(n=n, binding=binding(n), mass=n*m,
                         mean_span=2*sum(1/harmonics)/(n*c), rms_radius=math.sqrt(radius2),
                         elastic_fraction_of_fsum=value**2,
                         intact_energy=hbar**2*q*q/(2*n*m),
                         first_breakup_gap=binding(n)-binding(n-1)))
    impulses = []
    u = inputs['relative_center_wavenumber']
    for n, s in inputs['dimer_atom_cases']:
        indices = [j for j in range(abs(n-s), n+s+1, 2) if j]
        factors = [(c*j/2, 1 if j in (abs(n-s), n+s) else 2) for j in indices]
        phase = math.prod(((u+1j*t)/(u-1j*t))**num for t, num in factors)
        assert abs(phase-pole_factor(u,n,s,c)) < 1e-12
        advance = sum(num*2*t / (u*u+t*t) for t,num in factors)
        direct = np.angle(pole_factor(u+1e-5,n,s,c)/pole_factor(u-1e-5,n,s,c))/2e-5
        assert abs(advance+direct) < 1e-8
        impulses.append(dict(sizes=[n,s], fast_advance=advance/n, slow_shift=-advance/s))
    moment = lambda counts: sum(weight*binding(int(n))/int(n) for n,weight in counts.items())/sum(counts.values())
    A, B = inputs['atom_counts_A'], inputs['atom_counts_B']
    assert abs(moment(A)-moment(B)) < 1e-12 and sum(A.values()) == sum(B.values())
    target = hbar*q*q/(6*m)
    width = q * inputs['velocity_half_width']
    T = inputs['interrogation_time_over_pi']*math.pi
    sinc = np.sinc(T*width/(2*math.pi))
    lower = 3*form(3,q,c)**2*sinc**2
    upper = 0.
    for size, atoms in B.items():
        n = int(size)
        offset = hbar*q*q / (2*n*m) - target
        assert abs(np.sin(offset*T/2)) < 1e-12
        threshold = offset + (binding(n)-binding(n-1))/hbar-width
        upper += atoms/sum(B.values()) * n * (
            form(n,q,c)**2*(width/(abs(offset)-width))**2 +
            4/(T*threshold)**2)
    assert lower > 2 and upper < .02
    return dict(constituent_mass=m, inverse_length=c, clusters=rows, collisions=impulses,
                mixtures=dict(binding_per_atom=moment(A), A_peak_min=lower, B_peak_max=upper,
                              drive_angular_frequency=target, velocity_half_width=width/q))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    result = prediction()
    path = HERE/'results.json'
    if args.check:
        def verify(x, y):
            if isinstance(x, dict):
                assert x.keys() == y.keys()
                for k in x:
                    verify(x[k], y[k])
            elif isinstance(x, list):
                assert len(x) == len(y)
                for a,b in zip(x,y):
                    verify(a,b)
            else:
                assert math.isclose(x,y,rel_tol=1e-11,abs_tol=1e-12), (x,y)
        verify(result,json.loads(path.read_bytes()))
        print('3547 bound clusters and finite-window separation verified')
    else:
        with path.open('x',encoding='utf8',newline='\n') as out:
            out.write(json.dumps(result,indent=2)+'\n')
