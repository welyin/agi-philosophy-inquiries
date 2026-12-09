"""Compute filled physical plaquette energies on two smooth SU(2)-in-SU(4) hedgehogs."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def profile(r, v):
    x = r * v
    regular = np.where(abs(x) > 1e-4, x, 1.)
    one_minus_k_over_r2 = np.where(abs(x) > 1e-4, (1 - regular / np.sinh(regular)) / regular**2,
                                   1/6 - 7*x*x/360) * v**2
    h_over_r = np.where(abs(x) > 1e-4, (1 / np.tanh(regular) - 1 / regular) / regular,
                        1/3 - x*x/45) * v**2
    return one_minus_k_over_r2, h_over_r


def su2(vector):
    theta = np.linalg.norm(vector, axis=-1)
    return np.concatenate((np.cos(theta)[..., None],
                           vector * np.sinc(theta[..., None] / np.pi)), axis=-1)


def multiply(x, y):
    a, v = x[..., :1], x[..., 1:]
    b, w = y[..., :1], y[..., 1:]
    return np.concatenate((a*b - np.sum(v*w, axis=-1, keepdims=True),
                           a*w + b*v + np.cross(v, w)), axis=-1)


def inverse(x):
    return x * np.array([1., -1., -1., -1.])


def face_work(first, second, third, fourth):
    loop = multiply(multiply(first, second), multiply(inverse(third), inverse(fourth)))
    theta = np.arctan2(np.linalg.norm(loop[..., 1:], axis=-1), loop[..., 0])
    return theta


def shift(x, axis):
    return np.roll(x, -1, axis=axis)


def sum_work_and_gap(angles, boundaries):
    total = 0.
    largest = 0.
    for sides in np.ndindex(*(2,) * len(boundaries)):
        sl = [slice(0, -1)] * 3
        for axis, side in zip(boundaries, sides):
            if side:
                sl[axis] = slice(1, None)
        physical = angles[tuple(sl)]
        total += (8 * np.sin(physical / 8)**2).sum()
        largest = max(largest, float(physical.max()))
    # Directly populate 4 / 16 levels of one ring at the largest angle.
    eigangles = np.array([largest, -largest, 0., 0.])
    levels = np.sort((-2*np.cos((2*np.pi*np.arange(4)[:, None]+eigangles)/4)).ravel())
    exact = levels[:4].sum() + 8
    assert abs(exact - 8*np.sin(largest/8)**2) < 2e-12
    return total / 2**len(boundaries), float(levels[4]-levels[3])


def lattice(half, cells, v, nquad):
    axis = np.linspace(-half, half, cells+1)
    xyz = np.stack(np.meshgrid(axis, axis, axis, indexing='ij'), axis=-1)
    step = 2 * half / cells
    points, weights = np.polynomial.legendre.leggauss(nquad)
    units = np.eye(3)
    links = []
    for e in units:
        kernel = np.zeros(xyz.shape[:-1])
        for s, weight in zip((points+1)/2, weights/2):
            radius = np.linalg.norm(xyz + s*step*e, axis=-1)
            kernel += weight * profile(radius, v)[0]
        links.append(su2(step * kernel[..., None] * np.cross(e, xyz) / 2))
    scalar = -xyz * profile(np.linalg.norm(xyz, axis=-1), v)[1][..., None]
    internal = su2(step * scalar / 2)
    mag, higgs, gap = 0., 0., 2.
    for i in range(3):
        j, k = (i+1) % 3, (i+2) % 3
        mw, mg = sum_work_and_gap(face_work(links[j], shift(links[k], j),
                                            shift(links[j], k), links[k]), [i])
        hw, hg = sum_work_and_gap(face_work(links[i], shift(internal, i),
                                            links[i], internal), [j, k])
        mag += mw
        higgs += hw
        gap = min(gap, mg, hg)
    return 16 * np.array([mag, higgs]) / step, gap


def flux(half, v, order):
    # Twice the flux of Tr(Phi B) over six cube faces.
    points, w = np.polynomial.legendre.leggauss(order)
    r = half * np.sqrt(1 + points[None, :]**2 + points[:, None]**2)
    h = v / np.tanh(r*v) - 1 / r
    k = r*v / np.sinh(r*v)
    return 6 * half**3 * np.sum(np.outer(w,w) * h * (1-k*k) / r**3)


def evaluate(params):
    half = params['half_cube']
    eigenvalues = np.array(params['traceless_asymptotic_eigenvalues'])
    assert abs(eigenvalues.sum()) < 1e-12
    gaps = [float(eigenvalues[i]-eigenvalues[j]) for i,j in params['embedded_pairs']]
    volumes = [flux(half, v, params['surface_quadrature_order']) for v in gaps]
    assert all(abs(ref - flux(half,v,60)) < 1e-10 for ref,v in zip(volumes,gaps))
    rows = []
    for cells in params['intervals']:
        a = 2 * half / cells
        c_eff = a * np.sqrt(params['hopping_t'] / (8 * params['rotor_inertia']))
        details = []
        for v, ref in zip(gaps, volumes):
            (magnetic, internal), gap = lattice(half, cells, v, params['link_quadrature_order'])
            energy = magnetic + internal
            details.append(dict(root_gap=v, magnetic=magnetic, mixed=internal, sum=energy,
                                rel_error_to_surface=energy/ref-1, face_imbalance=(magnetic-internal)/ref,
                                W_frequency=2*c_eff/a*abs(np.sin(a*v/2)), min_band_gap_in_t=gap))
        rows.append(dict(n=cells, spacing=a, c_eff=c_eff, materials=details,
                         cube_energy_ratio=details[1]['sum']/details[0]['sum'],
                         charged_wave_gap_ratio=details[1]['W_frequency']/details[0]['W_frequency']))
    return dict(boundary_fluxes=volumes, continuum_cube_ratio=volumes[1]/volumes[0],
                infinite_space_energies=[4*np.pi*v for v in gaps], lattice=rows)


def consistent(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(consistent(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(consistent(x,y) for x,y in zip(a,b))
    return bool(np.isclose(a,b,rtol=2e-9,atol=2e-12))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    data=evaluate(json.loads((HERE/'inputs.json').read_bytes()))
    path=HERE/'results.json'
    if parser.parse_args().check:
        assert consistent(data,json.loads(path.read_bytes()))
        print('3343 two embedded cores, surface flux and finite-angle mass ratio checked')
    else:
        path.write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')
