"""Source work on a reconnected torus, from both the full filled sea and physical seam bonds."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def band_values(shape, shear, flux, angle, masses):
    lx, ly, lz = shape
    x, y, z = np.ix_(*(2*np.pi*np.arange(n)/n for n in shape))
    kx = x+(flux+shear*y)/lx
    def disp(k):
        return 2*(np.cos(angle)*np.sin(k)-np.sin(angle)*np.sin(3*k))
    vx = 2*(np.cos(angle)*np.cos(kx)-3*np.sin(angle)*np.cos(3*kx))
    kinetic = disp(kx)**2+disp(y)**2+disp(z)**2
    total = current = 0.
    for m in masses:
        energy = np.sqrt(m*m+kinetic)
        total -= energy.sum()
        current += np.sum(disp(kx)*vx/energy)/lx
    return total, current


def link_energy(shape, shear, flux, angle, masses):
    size = math.prod(shape)
    lx, ly, lz = shape
    h = np.zeros((size,size), complex)
    for index in np.ndindex(shape):
        row = np.ravel_multi_index(index,shape)
        for axis in range(3):
            eta = (-1)**sum(index[:axis])
            for span, weight in [(1,np.cos(angle)),(3,-np.sin(angle))]:
                dst = list(index)
                dst[axis] += span
                winding = dst[0]//lx
                dst[0] %= lx
                dst[1] = (dst[1]+shear*winding)%ly
                dst[2] %= lz
                col = np.ravel_multi_index(tuple(dst),shape)
                value = -1j*eta*weight*np.exp(1j*flux*winding)
                h[row,col] += value
                h[col,row] += value.conjugate()
    spatial = np.linalg.eigvalsh(h)
    return -sum(np.hypot(m,spatial).sum() for m in masses)


def report():
    mat = json.loads((HERE.parent/'3417'/'results.json').read_bytes())[-1]['root']
    angle,masses = mat['angle'],mat['masses']
    shape = (8,8,8)
    ky = np.pi/4
    alpha = np.pi/2
    runs = []
    for shear,flux in [(4,alpha),(0,alpha+4*ky)]:
        e0,j = band_values(shape,shear,flux,angle,masses)
        increment = .1
        e1,_ = band_values(shape,shear,flux+increment,angle,masses)
        run = {'shape':shape,'y_displacement':shear,'loop_phase':flux,
               'tagged_x_phase':(flux+shear*ky)%(2*np.pi),
               'filled_ground_current':j,'additional_flux':increment,'adiabatic_source_work':e1-e0}
        for offset in [0.,increment]:
            exact = link_energy(shape,shear,flux+offset,angle,masses)
            expect = band_values(shape,shear,flux+offset,angle,masses)[0]
            assert abs(exact-expect) < 2e-10
        shifts = [band_values(shape,shear,flux+e,angle,masses)[0] for e in [-1e-4,1e-4]]
        assert abs(j+(shifts[1]-shifts[0])/.0002) < 6e-8
        runs.append(run)
    assert runs[0]['filled_ground_current']*runs[1]['filled_ground_current'] < 0
    assert runs[0]['adiabatic_source_work']*runs[1]['adiabatic_source_work'] < 0
    return {'runs':runs}


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-10)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--check',action='store_true')
    path=HERE/'independent_results.json'
    result=report()
    if ap.parse_args().check:
        assert close(result,json.loads(path.read_bytes()))
        print('3421 full-link twist, matched tagged momentum and source work verified.')
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')
