"""A positive double-contact potential with the same one-energy calibration."""
import argparse
import cmath
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
B = .5


def potential(double):
    if not double:
        return np.array([0.]), 1.
    # Even wave cos(x) inside; cos(x-pi/4) outside. Same calibration as the point.
    v = .5*(math.tan(B)-math.tan(B-math.pi/4))
    return np.array([-B, B]), v


def amplitudes(k, mu, points, v):
    # Solve Lippmann-Schwinger at every point x_j exactly for incoming exp(ikx).
    k = np.atleast_1d(k)
    factor = -1j*mu*v/k
    distance = np.abs(points[:,None]-points[None,:])
    green_v = factor[:,None,None]*np.exp(1j*k[:,None,None]*distance)
    incident = np.exp(1j*k[:,None]*points)
    field = np.linalg.solve(np.eye(len(points))[None,:,:]-green_v, incident[:,:,None])[:,:,0]
    t = 1 + factor*np.sum(incident.conj()*field, axis=1)
    r = factor*np.sum(incident*field, axis=1)
    assert np.max(np.abs(np.abs(t)**2+np.abs(r)**2-1)) < 1e-12
    return t,r


def wavepacket(mu, points, v, order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    k, dk = 1+.5*nodes, weights/2
    xpos, dx = 8.5+3.5*nodes, 3.5*weights
    envelope = math.sqrt(8/3)*np.sin(math.pi*(k-.5))**2
    t,r = amplitudes(k, mu, points, v)
    reflection = abs(r)**2/2
    result = {'partner_impulse': float(np.sum(dk*envelope**2 * 2*k*reflection)), 'windows': []}
    for time in (24.,36.):
        kernel = np.exp(1j*np.outer(xpos,k))
        measure = dk*envelope*np.exp(1j*(15*k - time*k*k/(2*mu)))/math.sqrt(2*math.pi)
        left = kernel @ (r*measure)/2
        right = kernel @ ((t-1)*measure)/2
        wl,wr = float(dx@abs(left)**2),float(dx@abs(right)**2)
        result['windows'].append({'time':time,'rewired_left':wl,'rewired_right':wr,
                                  'right_minus_left':wr-wl, 'right_over_left':wr/wl,
                                  'A_length_one_right_minus_left':(wr-wl)*3/45})
    return result


def circle_energy(length, mu, double):
    # Solve from Neumann outer and central boundaries, at *fixed physical* b.
    _, v = potential(double)
    b = B if double else 0.
    strength = 2*mu*v if double else mu*v
    lo,hi=0., math.pi/(2*max(b,length/2-b))
    for _ in range(68):
        k=(lo+hi)/2
        jump=k*(math.tan(k*b)+math.tan(k*(length/2-b)))
        if jump < strength:
            lo=k
        else:
            hi=k
    return ((lo+hi)/2)**2/(2*mu)


def pressure(L,mu,double):
    def derivative(h):
        return (circle_energy(L-h,mu,double)-circle_energy(L+h,mu,double))/(2*h)
    p=derivative(.0003)
    assert abs(derivative(.00015)-p)<3e-10
    return p


def circle_grid(L, mu, double, n):
    # Periodic position-grid operator acts on both parities, no matching formula.
    points, v = potential(double)
    dx=L/n
    lap=2*np.eye(n)-np.roll(np.eye(n),1,axis=0)-np.roll(np.eye(n),-1,axis=0)
    H=lap/(2*mu*dx**2)
    for point in points:
        j=round(point/dx)
        assert abs(j*dx-point)<1e-12
        H[j % n,j % n] += v/dx
    return float(np.linalg.eigvalsh(H)[0])


def run():
    out={}
    for double,name in [(False,'point'),(True,'two_layers')]:
        points, v=potential(double)
        out[name]={'relative_positions':points.tolist(),'strength_per_point':v,'samples':[]}
        for mu in (1.,1.5):
            t,r=amplitudes(1,mu,points,v)
            se,so = (t+r)[0],(t-r)[0]
            if mu==1:
                assert abs(se+1j)<1e-12
            slow=wavepacket(mu,points,v,80)
            packet=wavepacket(mu,points,v,144)
            err=max(abs(a[key]-b[key]) for a,b in zip(packet['windows'],slow['windows'])
                    for key in ('rewired_left','rewired_right'))
            row={'mu':mu,'even_space_phase_at_k1_rad':cmath.phase(se),
                 'odd_space_phase_at_k1_rad':cmath.phase(so),'plane_rewired_left':float(abs(r[0])**2/4),
                 'plane_rewired_right':float(abs(t[0]-1)**2/4),'packet':packet,
                 'quadrature_max_change':err,'circle':[]}
            for L in (6.,10.):
                ground=circle_energy(L,mu,double)
                grids=[circle_grid(L,mu,double,n) for n in (120,240)]
                extrap=(4*grids[1]-grids[0])/3
                assert abs(extrap-ground)<1e-7
                row['circle'].append({'length':L,'energy_continuum':ground,
                    'ground_energy_120_240_cells':grids,'extrapolated_grid_error':extrap-ground,
                    'outward_force_fixed_layer_spacing':pressure(L,mu,double)})
            out[name]['samples'].append(row)
    return out


def close(actual, saved):
    if isinstance(actual,dict):
        return actual.keys()==saved.keys() and all(close(v,saved[k]) for k,v in actual.items())
    if isinstance(actual,list):
        return len(actual)==len(saved) and all(close(x,y) for x,y in zip(actual,saved))
    return math.isclose(actual,saved,abs_tol=4e-10,rel_tol=1e-10)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    result=run()
    dest=HERE/'independent_results.json'
    if args.check:
        if not close(result,json.loads(dest.read_text(encoding='utf-8'))):
            raise SystemExit('3330 independent results differ')
        print('3330 independent wavepacket and circle check passed')
    else:
        dest.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
