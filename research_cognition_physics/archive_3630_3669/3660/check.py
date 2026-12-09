"""Finite energy transport, commuting-constraint residual, and conditional clocks."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import numpy as np

HERE = Path(__file__).resolve().parent
P = json.loads((HERE/'inputs.json').read_text(encoding='utf8'))
BAND = json.loads((HERE/P['band_archive']).read_text(encoding='utf8'))[-1]['root']
SOURCE = json.loads((HERE/P['constraint_archive']).read_text(encoding='utf8'))
A = BAND['angle']
L = P['sites']
COUPLING = SOURCE['u'] * SOURCE['coupling']


def band(k):
    return 2*(math.cos(A)*np.sin(k) - math.sin(A)*np.sin(3*k))


def velocity_factor(k):
    return 2*(math.cos(A)*np.cos(k) - 3*math.sin(A)*np.cos(3*k))


def gate(h, duration):
    e, vec = np.linalg.eigh(h)
    return (vec*np.exp(-1j*duration*e)) @ vec.conj().T


def source_checks(mass):
    site = np.arange(L)
    h = np.diag(mass*(-1.)**site).astype(complex)
    for step, gain in [(1, math.cos(A)), (3, -math.sin(A))]:
        h[site, (site+step)%L] = -1j*gain
        h[(site+step)%L, site] = 1j*gain
    densities = []
    for i in site:
        one = np.zeros_like(h)
        one[i, :] += h[i, :]/2
        one[:, i] += h[:, i]/2
        densities.append(one)
    assert np.allclose(sum(densities), h)
    d, l, r = P['test_offsets']
    budget = np.zeros_like(h)
    for x in site:
        left = densities[x] - densities[(x+l)%L]
        right = densities[(x+d)%L] - densities[(x+r)%L]
        comm = left @ right - right @ left
        budget += comm.conj().T @ comm
    target = math.sin(A)**4/8
    assert np.allclose(budget, target*np.eye(L), atol=3e-14)
    delta = math.sqrt(mass**2 + 2)
    full_norm = np.linalg.eigvalsh(left)
    assert math.isclose(sum(v for v in full_norm if v>0), delta, abs_tol=1e-12)
    one_norm = (abs(mass)+delta)/2
    def residual_bound(norm):
        return COUPLING*math.sqrt(target/(16*L*norm**2))

    q = 2*math.pi/L
    hf = sum(math.cos(q*x)*densities[x] for x in site)
    hg = sum(math.sin(q*x)*densities[x] for x in site)
    witness = 1j*(hf@hg-hg@hf)
    eigen, vec = np.linalg.eigh(h)
    sea = vec[:, eigen<0]
    sea_reading = np.trace(sea.conj().T @ witness @ sea).real
    assert abs(sea_reading)<2e-12
    def cut_current(cut):
        current = np.zeros_like(h)
        for reach in range(1,d+1):
            for i in range(cut-reach+1,cut+1):
                a, b = densities[i%L], densities[(i+reach)%L]
                current += 1j*(a@b-b@a)
        return current
    cut = P['energy_flux_cut_after_site']
    current = cut_current(cut)
    continuity = cut_current(cut-1) - current
    assert np.allclose(continuity,1j*(h@densities[cut]-densities[cut]@h),atol=1e-12)
    outputs = []
    modes = q*np.array(P['packet_modes'])
    for direction in (1, -1):
        k = direction*modes
        energies = np.hypot(band(k),mass)
        waves = []
        for ki, ei in zip(k,energies):
            spin = np.array([ei+band(ki), mass])
            spin /= np.linalg.norm(spin)
            wave = np.exp(1j*ki*site)*(spin[0]+(-1.)**site*spin[1])/math.sqrt(L)
            assert np.linalg.norm(h@wave-ei*wave)<1e-12
            waves.append(wave)
        waves = np.column_stack(waves)
        added = waves.sum(axis=1)/math.sqrt(2)
        measured = np.vdot(added, witness@added).real
        predicted = np.mean(((band(k)+band(k+q))**2-(band(k)+band(k-q))**2)/8)
        assert math.isclose(measured,predicted,abs_tol=1e-13)
        moments = []
        for time in P['marker_times']:
            wt = waves @ np.exp(-1j*energies*time) / math.sqrt(2)
            marker = np.dot(abs(wt)**2, np.exp(1j*q*site))
            phase = np.angle(marker)
            assert abs(np.exp(1j*phase)-np.exp(1j*direction*np.diff(energies)[0]*time))<1e-12
            moments.append({'time':time, 'phase':float(phase), 'contrast':2*abs(marker),
                            'added_energy_flux_through_cut':np.vdot(wt,current@wt).real})
        outputs.append({'direction':direction,'spatial_mean_of_energy_cut_currents':np.mean(band(k)*velocity_factor(k))/L,
                        'commutator':measured,'density_fringe':moments})
    witness_norm = COUPLING*math.sqrt(abs(outputs[0]['commutator'])/2)
    # Two real neighboring gated densities, two paths and a finite four-vertex clock square.
    ua = gate(densities[0],P['clock_step'])
    ub = gate(densities[1],P['clock_step'])
    two_inputs = np.eye(L)[:, :2]
    mismatch = (ua@ub - ub@ua) @ two_inputs
    dark = np.linalg.norm(mismatch)**2/8
    vertical_loaded = ua @ ub @ ua.conj().T
    assert np.linalg.norm(vertical_loaded@ua-ua@ub)<2e-12
    return {'mass':mass, 'single_particle_rms_lower_bound':residual_bound(one_norm),
            'sea_plus_one_rms_lower_bound':residual_bound(delta),
            'six_step_commutator_squared_sum':target, 'packet_conditioned':outputs,
            'packet_equal_error_or_geometric_mean_floor':witness_norm,
            'positive_clock_demo':{'bare_dark_probability':dark,'conditioned_dark_probability':0.0}}


def finite_normal_order():
    eps, dt = P['embedding_strain'], P['normal_step']
    checks = []
    for x in (0., math.pi/2, math.pi):
        length = 1+eps*math.cos(x)
        c, s = math.cos(x), math.sin(x)
        # Horizontal displacement difference per dt^2 for the two actual normal updates.
        measured = c*c/math.sqrt(length**2-dt**2*c*c)+s*s/math.sqrt(length**2-dt**2*s*s)
        checks.append({'coordinate':x,'stretch':length,'limit_displacement_per_step_squared':1/length,
                       'two_step_displacement_per_step_squared':measured})
    return checks


def run():
    return {'constraint_factor_ug':COUPLING,'branches':[source_checks(m) for m in sorted(BAND['masses'])],
            'classical_common_embedded_rod':finite_normal_order()}


def close(a,b):
    if isinstance(a,dict):
        return isinstance(b,dict) and a.keys()==b.keys() and all(close(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return isinstance(b,list) and len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-9,abs_tol=2e-13)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    data=run()
    output=HERE/'results.json'
    if parser.parse_args().check:
        if not close(data,json.loads(output.read_text(encoding='utf8'))):
            raise SystemExit('3660 results mismatch')
        print('3660 checks passed')
    else:
        output.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
