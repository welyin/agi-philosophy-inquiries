"""Clock backreaction in a periodic 12^3 Cartan/elastic harmonic register."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SIDE, MASS, INERTIA, SPRING = 12, 600000., 10000., 4.
COLORS = np.array([[1/math.sqrt(2), -1/math.sqrt(2), 0, 0],
                   [.5, .5, -.5, -.5], [0, 0, 1/math.sqrt(2), -1/math.sqrt(2)]])
PLANES = [(0, 1), (0, 2), (1, 2)]
TIMES = [5, 10, 20, 40, 60, 100]


def spectrum(theta):
    z = 1 - 4*(1-math.cos(theta/4))/60
    samples = []
    for n in itertools.product(range(SIDE), repeat=3):
        d = np.exp(2j*math.pi*np.array(n)/SIDE)-1
        curl = np.zeros((3, 3), complex)
        for plane, (i, j) in enumerate(PLANES):
            curl[plane, j], curl[plane, i] = d[i], -d[j]
        dyn = np.zeros((10, 10), complex)
        dyn[0, 0] = (60*z*z+SPRING*np.vdot(d, d).real)/MASS
        c = math.cos(theta/4)
        for channel, factor in enumerate([c, (1+c)/2, 1]):
            sl = slice(1+3*channel, 4+3*channel)
            dyn[sl, sl] = z/(8*INERTIA)*curl.conj().T@np.diag([factor, 1, 1])@curl
        dyn[0, 1:4] = -z*math.sin(theta/4)/math.sqrt(2*MASS*INERTIA)*curl[0]
        dyn[1:4, 0] = dyn[0, 1:4].conjugate()
        eig, vec = np.linalg.eigh(dyn)
        assert min(eig)>-1e-14
        vec = vec[:, eig>1e-13]
        freq = np.sqrt(eig[eig>1e-13])
        s_read = vec[0]/math.sqrt(MASS)
        flux_read = np.array([curl[2]@vec[1+3*b:4+3*b]/math.sqrt(INERTIA)
                              for b in range(3)])
        samples.append((freq, s_read, COLORS.T@flux_read))
    w = np.concatenate([v[0] for v in samples])
    s = np.concatenate([v[1] for v in samples])
    flux = np.concatenate([v[2] for v in samples], axis=1)
    return z, w, s, flux


def clock(theta):
    z, w, s, flux = spectrum(theta)
    vol = SIDE**3
    def response(current, multiple=2):
        # Spatially local excitation. Each term is an orthogonal color branch.
        coupling = -multiple*z*s + current*z*flux/2
        weights = np.abs(coupling)**2/(2*vol*w**3)
        line_variance = np.sum(weights*w**2, axis=1)
        output = []
        for t in TIMES:
            cosine_change = 1-np.cos(w*t)
            # Remove just the unperturbed vertical carrier; keep recoil phase.
            coherent = np.exp(-weights@cosine_change+1j*(weights@(w*t-np.sin(w*t))))
            signal = np.mean(coherent)
            common = -coupling.conjugate()*cosine_change/(vol*w*w)
            mean_flux = np.sum(flux*common, axis=1).real
            displacement = np.sum(s*common, axis=1).real
            output.append({'time':t, 'contrast':float(abs(signal)), 'recoil_phase':float(np.angle(signal)),
                           'max_conditional_abs_color_flux':float(max(abs(mean_flux))),
                           'average_local_support_displacement':float(displacement.mean())})
        return {'rms_line_width':float(math.sqrt(line_variance.mean())), 'time_samples':output}
    rms_s = float(math.sqrt(np.sum(abs(s)**2/(2*vol*w))))
    rms_flux = np.sqrt(np.sum(abs(flux)**2/(2*vol*w), axis=1))
    covariance = np.sum((s*flux.conjugate()).real/(2*vol*w), axis=1)
    gaussian_factor = np.exp(.5*(rms_s**2-rms_flux**2/16)-1j*covariance/4)
    return {'theta':theta, 'equilibrium_z':z, 'vertical_gap':2*z,
            'support_ground_state_rms':rms_s, 'color_flux_ground_state_rms':rms_flux.tolist(),
            'uniform_support_frequency':.01*z,
            'gaussian_frozen_first_moment_low':float(2*z*np.mean(gaussian_factor.real+gaussian_factor.imag)),
            'gaussian_frozen_first_moment_high':float(4*z*np.mean(gaussian_factor.real)),
            'with_ring_current':response(1.), 'support_force_only':response(0.),
            'upper_band_clock':response(0., multiple=4)}


def ring_calibration():
    # A scalar density grating on the four actual corners selects one orbital.
    position=np.arange(4)
    ground=np.ones(4,complex)/2
    values=[]
    for target in (1,2):
        excited=np.exp(1j*target*math.pi*position/2)*ground
        def gap(phi):
            shift=np.roll(np.eye(4,dtype=complex),1,axis=0)
            h=-np.exp(1j*phi/4)*shift
            h=h+h.conjugate().T
            return float((np.vdot(excited,h@excited)-np.vdot(ground,h@ground)).real)
        h=1e-5
        slope=(gap(h)-gap(-h))/(2*h)
        assert abs(abs(slope)-(.5 if target==1 else 0.))<1e-9
        values.append({'target_orbital':target,'gap':gap(0.),'absolute_flux_slope':abs(slope)})
    return values


def scalar_trajectory(step):
    # Exact exponential onsite potential at zero applied flux; initial rest.
    x = np.zeros((SIDE,)*3)
    v = np.zeros_like(x)
    c = (0, 0, 0)
    def force(q):
        z = np.exp(-q)
        out = 60*z*(z-1)
        for a in range(3):
            out += SPRING*(np.roll(q, 1, a)+np.roll(q, -1, a)-2*q)
        out[c] += 2*z[c]
        return out/MASS
    a = force(x)
    read = []
    for i in range(1, int(300/step)+1):
        x += step*v + .5*step**2*a
        new_a = force(x)
        v += .5*step*(a+new_a)
        a = new_a
        if i in [int(t/step) for t in (40, 100, 200, 300)]:
            z = np.exp(-x)
            stored = MASS*np.sum(v*v)/2+30*np.sum((z-1)**2)
            stored += SPRING/2*sum(np.sum((x-np.roll(x, 1, a))**2) for a in range(3))
            read.append({'time':i*step, 'local_displacement':float(x[c]),
                         'instantaneous_clock_gap':float(2*z[c]),'support_energy':float(stored),
                         'total_energy_error':float(stored+2*z[c]-2)})
    return read


def run():
    zero, magnetic = clock(0.), clock(math.pi/6)
    delta = magnetic['vertical_gap']-zero['vertical_gap']
    phase = []
    for a, b in zip(zero['with_ring_current']['time_samples'],magnetic['with_ring_current']['time_samples']):
        phase.append({'time':a['time'],'phase_magnetic_minus_zero':
                      -delta*a['time']+b['recoil_phase']-a['recoil_phase']})
    fine, coarse = scalar_trajectory(.25), scalar_trajectory(.5)
    assert max(abs(v['total_energy_error']) for v in fine)<1e-6
    assert max(abs(a['local_displacement']-b['local_displacement'])
               for a,b in zip(fine,coarse))<1e-6
    assert zero['with_ring_current']['rms_line_width']>2*zero['support_force_only']['rms_line_width']
    assert abs(zero['vertical_gap']/zero['uniform_support_frequency']-200)<1e-12
    return {'box':[SIDE]*3,'M':MASS,'I':INERTIA,'neighbor_spring':SPRING,
            'four_corner_matrix_check':ring_calibration(),
            'zero_flux':zero,'magnetic_flux':magnetic,'vertical_gap_difference':delta,
            'equal_laboratory_time_signal':phase,'nonlinear_support_only_zero_flux':fine}


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-9)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    result=run()
    target=HERE/'independent_results.json'
    if args.check:
        assert close(result,json.loads(target.read_text(encoding='utf-8')))
        print('3345 clock recoil and energy ledger passed')
    else:
        target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
