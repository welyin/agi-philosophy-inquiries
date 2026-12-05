"""Angle-resolved timelike baryon pairs and the information in a public direction record."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
SIGMA = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
TRIPLET = np.column_stack([(s @ (1j*SIGMA[1])).flatten()/np.sqrt(2) for s in SIGMA])


def transfer(t, mu, azimuth, phase):
    sine = np.sqrt(1-mu**2)
    n = np.array([sine*np.cos(azimuth),sine*np.sin(azimuth),mu])
    tensor = np.eye(3) + (t*np.exp(1j*phase)-1)*np.outer(n,n)
    return TRIPLET @ tensor[:,:2]


def spin_z(state):
    return np.vdot(state, np.kron(SIGMA[2],np.eye(2)) @ state).real / np.vdot(state,state).real


def cases(energy, fitted, stat, systematic):
    m = .93827209  # approximate proton mass in GeV, precision small relative to the shape errors
    t = fitted * 2*m/energy
    hi, lo = (fitted+stat+systematic)*2*m/energy, (fitted-stat-systematic)*2*m/energy
    phase = np.pi/3
    k0, k1 = [transfer(t,0,az,phase) for az in (0,np.pi/2)]
    gram = k0.conj().T@k0
    complement = k1.conj().T@k1
    assert np.allclose(gram,np.diag([t*t,1]))
    assert np.allclose(gram+complement,(1+t*t)*np.eye(2))
    full = np.vstack([k0,k1])/np.sqrt(1+t*t)
    bell = np.eye(2).reshape(4)/np.sqrt(2)
    assert np.allclose(np.kron(full.conj().T@full,np.eye(2))@bell,bell)
    # A fine angle is public: each contraction must separately undo its own filter.
    min_weight = min(1.,t*t)
    for branch in [k0,k1]:
        herald = np.sqrt(min_weight)*np.linalg.pinv(branch)
        assert np.linalg.norm(herald,2) <= 1+1e-12
        assert np.allclose(herald@branch,np.sqrt(min_weight)*np.eye(2))
    inputs = [np.array([1,1])/np.sqrt(2), np.array([1,1j])/np.sqrt(2)]
    spins = [spin_z(k0@x) for x in inputs]
    assert np.allclose(spins,2*t/(1+t*t)*np.array([-np.sin(phase),np.cos(phase)]))
    # Exact quadrature for both the trace and minimum eigenvalue, averaged over a registered finite aperture.
    cap = .8
    nodes, weights = np.polynomial.legendre.leggauss(6)
    mean_trace = success = 0.
    for u,w in zip(nodes*cap,weights/2):
        k = transfer(t,u,.24,phase)
        h = k.conj().T @ k
        eig = np.linalg.eigvalsh(h)
        expected = np.sort([1, u*u+t*t*(1-u*u)])
        assert np.allclose(eig, expected)
        mean_trace += w*eig.mean()
        success += w*eig[0]
    avg = t*t+(1-t*t)*cap**2/3
    assert np.isclose(success/mean_trace, 2*min(1.,avg)/(1+avg))
    leak = abs(1-t*t)/(1+t*t)
    gamma = .6  # pointer overlap
    pointers = [np.diag([1.,0.]), np.outer([gamma,np.sqrt(1-gamma**2)],
                                            [gamma,np.sqrt(1-gamma**2)])]
    difference = (t*t-1)/(1+t*t)*(pointers[0]-pointers[1])
    assert np.isclose(np.abs(np.linalg.eigvalsh(difference)).sum()/2,leak*np.sqrt(1-gamma**2))
    efficiency = lambda u: 2*min(1,u*u)/(1+u*u)
    endpoints = [efficiency(lo),efficiency(hi)] + ([1.] if lo<=1<=hi else [])
    return {'printed_energy_GeV_ratio_stat_sys':[energy,fitted,stat,systematic], 'longitudinal_to_transverse_amplitude':t,
            'equatorial_herald_fraction_relative_to_unpolarised_births':efficiency(t),
            'equatorial_working_interval_for_fraction':[min(endpoints),max(endpoints)],
            'resolved_finite_aperture_relative_fraction':success/mean_trace,
            'fine_record_distinguishability':leak,'partially_overlapping_pointer_distinguishability':leak*np.sqrt(1-gamma**2),
            'proposed_two_spin_readings_for_phase_pi_over_three':spins,
            'phase_independent_squared_spin_sum':sum(s*s for s in spins)}


def clean(value):
    if isinstance(value,dict):
        return {k:clean(v) for k,v in value.items()}
    if isinstance(value,list):
        return [clean(v) for v in value]
    return float(f'{value:.10g}') if isinstance(value,(float,np.floating)) else value


if __name__=='__main__':
    result=clean({str(e):cases(e,r,a,b) for e,r,a,b in [(2.125,1.18,.04,.01),(2.396,.76,.10,.02)]})
    wire=json.dumps(result,sort_keys=True,indent=2)+'\n'
    if '--check' in sys.argv:
        assert result==json.loads((HERE/'independent_results.json').read_bytes())
        print('1952 public direction record',hashlib.sha256(wire.encode()).hexdigest()[:12])
    else:
        print(wire,end='')
