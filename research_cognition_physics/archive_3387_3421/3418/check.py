"""Frequency-dependent torque from the same occupied bands as the matched transverse kernel."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def on_three_axes(x):
    return x[:, None, None] + x[None, :, None] + x[None, None, :]


def spectrum(size, angle, masses):
    k = np.pi*((np.arange(size)+0.5)/size-0.5)
    c, s = np.cos(angle), np.sin(angle)
    f = 2*(c*np.sin(k)-s*np.sin(3*k))
    g = -2*(s*np.sin(k)+c*np.sin(3*k))
    xs, gs, ys = (on_three_axes(v) for v in (f*f, g*g, f*g))
    contact = 0.
    bands = []
    for m in masses:
        mp = m*(c-s)/(c+s)
        w = m*m+xs
        e = np.sqrt(w)
        # Squared wedge of the four-vector (f_x,f_y,f_z,m) and its angle derivative.
        # This version remains well conditioned near the first pair threshold.
        prod = m*g-mp*f
        wedge = on_three_axes(prod**2)
        pair = (f[:, None]*g[None, :] - g[:, None]*f[None, :])**2
        wedge += pair[:, :, None]+pair[:, None, :]+pair[None, :, :]
        transition = wedge/w
        assert np.max(abs(transition-(gs+mp*mp-(ys+m*mp)**2/w))) < 3e-13
        contact += np.mean(e)
        bands.append((4*w, transition/e))
    stiffness = contact-sum(np.mean(v) for _, v in bands)
    return stiffness, bands


def compute(cfg):
    saved = json.loads((HERE/cfg['root_result']).read_text(encoding='utf8'))[-1]['root']
    masses = saved['masses']
    edge = 2*min(masses)
    rows = []
    for size in cfg['mesh']:
        stiffness, bands = spectrum(size, saved['angle'], masses)

        def extra_inertia(z2):
            return sum(np.mean(matrix/(pair_squared-z2)) for pair_squared, matrix in bands)

        static_addition = extra_inertia(0)
        edge_addition = extra_inertia(edge**2)
        critical = stiffness/edge**2-edge_addition
        modes = []
        for inertia in cfg['inertia_per_site']:
            row = {'bare_inertia_per_site': inertia}
            if inertia > critical:
                lo, hi = 0., edge**2
                for _ in range(49):
                    mid = (lo+hi)/2
                    if stiffness > mid*(inertia+extra_inertia(mid)):
                        lo = mid
                    else:
                        hi = mid
                root = (lo+hi)/2
                mass_slope = inertia+sum(np.mean(v*p/(p-root)**2) for p, v in bands)
                row.update({'frequency': math.sqrt(root), 'adiabatic_bare': math.sqrt(stiffness/inertia),
                            'low_frequency_effective': math.sqrt(stiffness/(inertia+static_addition)),
                            'inertia_at_pole': extra_inertia(root),
                            'fraction_of_bare_impulse_spectral_weight': inertia/mass_slope})
            else:
                row['subthreshold_pole'] = False
            modes.append(row)
        rows.append({'mesh': size, 'threshold': edge, 'static_stiffness': stiffness,
                     'added_inertia_at_zero': static_addition, 'added_inertia_at_edge': edge_addition,
                     'critical_bare_inertia': critical, 'modes': modes})
    assert abs(rows[-1]['static_stiffness'] - saved['stiffness_per_site']) < 1e-10
    assert abs(rows[-1]['critical_bare_inertia'] - rows[-2]['critical_bare_inertia']) < 5e-6
    return rows


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    if isinstance(a,bool):
        return a is b
    return math.isclose(a,b,rel_tol=2e-8,abs_tol=1e-10)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    cfg = json.loads((HERE/'inputs.json').read_text(encoding='utf8'))
    result = compute(cfg)
    dest = HERE/'results.json'
    if parser.parse_args().check:
        assert close(result,json.loads(dest.read_text(encoding='utf8')))
        print('3418 causal material torque, threshold and residues verified.')
    else:
        dest.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n',encoding='utf8')
