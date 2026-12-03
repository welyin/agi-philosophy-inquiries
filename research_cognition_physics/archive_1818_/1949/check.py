"""Integrate pole residues of a charged pair, with no input line splitting or mass fit."""
import hashlib
import importlib
import json
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial import Polynomial

HERE = Path(__file__).resolve().parent


def lines(binding, masses, charges, field, frequency):
    springs = masses*frequency**2 + binding
    rows = []
    for helicity in (-1, 1):
        diag = [Polynomial([k, -helicity*field*q, -m])
                for k,q,m in zip(springs, charges, masses)]
        det = diag[0]*diag[1] - binding**2
        numerator = charges[0]**2*diag[1]+charges[1]**2*diag[0]+2*charges.prod()*binding
        poles = det.roots()
        assert np.max(abs(poles.imag)) < 1e-12
        for pole in sorted(poles.real):
            if pole <= 0:
                continue
            area = -pole*numerator(pole)/det.deriv()(pole)
            assert area > 0
            rows.append((helicity, pole, area))
        # Verify the complete positive and negative pole expansion away from the lines.
        probe = .3+.25j
        residues = [numerator(w)/det.deriv()(w) for w in poles]
        assert np.isclose(sum(a/(probe-w) for a,w in zip(residues,poles)), numerator(probe)/det(probe))
    return rows


def moments(rows):
    return [sum(area for _,_,area in rows), sum(-sign*energy*area for sign,energy,area in rows)]


def inverse_masses(total, odd, field):
    difference = odd/(field*total)
    return np.array([(total-difference)/2, (total+difference)/2])


def charged_birth_counts():
    seed_dir = HERE.parents[2]/'猜想'/'知行闭环的分化与物质生成猜想'/'闭环分化验证'
    sys.path.insert(0, str(seed_dir))
    try:
        gate = importlib.import_module('quantum_recursive_ports').ENCODE
    finally:
        sys.path.pop(0)
    frame = np.array([[1, 1], [1j, -1j]])/np.sqrt(2)
    encoded = np.kron(frame, frame).conj().T @ gate @ frame
    positive_count = np.diag([2, 1, 1, 0])
    negative_count = 2*np.eye(4)-positive_count
    assert np.allclose(positive_count@encoded, encoded) and np.allclose(negative_count@encoded, encoded)
    return [1, 1]


def collect():
    cfg = json.loads((HERE/'inputs.json').read_bytes())
    masses = np.array(cfg['masses'])
    charges = np.array(cfg['charges'])
    field = cfg['magnetic_field']
    # Held out from the bound-pair measurement: independent free velocity evolution.
    turn = np.array([[0., 1.], [-1., 0.]])
    free = [np.max(np.linalg.eigvals(q*cfg['heldout_field']*turn/m).imag)
            for q,m in zip(charges, masses)]
    out = []
    for binding in cfg['bindings']:
        rows = lines(binding, masses, charges, field, cfg['trap_frequency'])
        total, odd = moments(rows)
        restricted = moments([row for row in rows if row[1] <= cfg['cutoff_energy']])
        inv = inverse_masses(total, odd, field)
        assert np.allclose([total,odd], [(charges**2/masses).sum(), field*(charges**3/masses**2).sum()])
        assert np.allclose(inv, 1/masses)
        assert np.allclose(free, cfg['heldout_field']*inv)
        out.append({'binding': binding, 'energy_and_area_by_polarisation': rows,
                    'total_area': total, 'signed_first_moment': odd,
                    'finite_window_moments': restricted, 'inferred_inverse_masses': inv.tolist(),
                    'heldout_free_cyclotron_frequencies': (cfg['heldout_field']*inv).tolist()})
    # A charged transfer on two sites has a state-dependent longitudinal moment.
    # Same continuum kinetic curvature is not an operator identity on a finite qubit.
    h = np.array([[0., -1.], [-1., 0.]])
    d = np.diag([-.5, .5])
    comm = lambda x,y: x@y-y@x
    double = comm(d, comm(h,d))
    eigen = np.linalg.eigvalsh(double)
    assert np.allclose(eigen, [-1, 1]) and np.isclose(np.trace(double), 0)
    tails = [cfg['area_tail_bound'], cfg['first_moment_tail_bound']]
    # Bounds applied to illustrative calibrated incomplete moments, not asserted of the cutoff above.
    lobs, cobs = 1.47, -.57
    corners = [inverse_masses(l, c, field) for l in [lobs,lobs+tails[0]]
               for c in [cobs-tails[1],cobs+tails[1]]]
    assert np.all(np.min(corners,axis=0) <= 1/masses) and np.all(1/masses <= np.max(corners,axis=0))
    gain_error = cfg['absolute_area_scale_uncertainty']
    gain_cases = [inverse_masses(total/gain, odd/gain, field)
                  for gain in (1-gain_error, 1+gain_error)]
    assert np.isclose(np.diff(gain_cases[0]).item(), np.diff(gain_cases[1]).item())
    return {'original_birth_counts_of_positive_and_negative_carriers': charged_birth_counts(),
            'two_physical_bindings': out, 'free_velocity_test': free,
            'inverse_masses_at_both_common_gain_limits': [a.tolist() for a in gain_cases],
            'finite_site_double_commutator_eigenvalues': eigen.tolist(),
            'illustrative_certified_inverse_mass_enclosures': np.array([np.min(corners,axis=0),np.max(corners,axis=0)]).T.tolist()}


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):
        return [clean(v) for v in x]
    return float(f'{x:.10g}') if isinstance(x,(float,np.floating)) else x


if __name__=='__main__':
    result = clean(collect())
    wire = json.dumps(result, sort_keys=True, indent=2)+'\n'
    if '--check' in sys.argv:
        assert result == json.loads((HERE/'results.json').read_bytes())
        print('1949 calibrated magnetic spectral moments',hashlib.sha256(wire.encode()).hexdigest()[:12])
    else:
        print(wire,end='')
