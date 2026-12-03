"""Audit the energy and electrode signal of a resolved-site record in the spin-memory molecule."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def endpoints(tunnel, dipole, relative_field, distinguishability, copies=1):
    bias = 0.1 * dipole * relative_field  # meV; charge measured in elementary-charge units
    h = np.array([[0., tunnel], [tunnel, bias]])
    levels, vectors = np.linalg.eigh(h)
    ground, excited = vectors.T
    gap = levels[1] - levels[0]
    overlap = math.sqrt(1 - distinguishability**2)
    one = np.array([1., 0.])
    other = np.array([overlap, distinguishability])
    first = np.ones(1)
    second = np.ones(1)
    for _ in range(copies):
        first = np.kron(first, one)
        second = np.kron(second, other)
    joint = np.stack([ground[0] * first, ground[1] * second])
    reduced = joint @ joint.T
    site_pop = ground[1]**2
    measured_energy = np.trace(h @ reduced) - levels[0]
    p_excited = excited @ reduced @ excited
    p_direct = 1-site_pop
    helstrom = p_direct*np.outer(first, first) - site_pop*np.outer(second, second)
    best_actual_guess = (1+sum(abs(np.linalg.eigvalsh(helstrom))))/2
    total_overlap = overlap**copies
    analytic = 2*tunnel**2/gap * (1-total_overlap)
    assert math.isclose(measured_energy, analytic, abs_tol=1e-10)
    assert math.isclose(measured_energy, gap*p_excited, abs_tol=1e-10)
    assert np.allclose(np.diag(reduced), [p_direct, site_pop])
    assert math.isclose(best_actual_guess, (1+math.sqrt(max(0,1-4*site_pop*p_direct*total_overlap**2)))/2)
    return {
        'relative_field_kV_per_cm':relative_field,
        'gap_meV':round(gap, 9),
        'indirect_site_probability':round(site_pop, 9),
        'induced_charge_magnitude_in_e_at_200nm':round(dipole/200*site_pop, 9),
        'minimum_deposit_meV_at_specified_marker':round(measured_energy, 9),
        'excited_state_probability':round(p_excited, 9),
        'best_guess_at_actual_occupation_prior':round(best_actual_guess, 9),
        'guess_without_marker':round(max(site_pop,p_direct), 9),
    }


def calculate():
    t, d, visibility = 6., 8.15, 0.8
    rows = [endpoints(t,d,f,visibility) for f in (-20., 0., 20.)]
    corners = [endpoints(a,b,20.,visibility)['minimum_deposit_meV_at_specified_marker']
               for a in (5.5,6.5) for b in (8.10,8.20)]
    copied = endpoints(t,d,0.,visibility, copies=2)
    # A public action may instead copy the already-existing orthogonal pointer readout.
    # Such a trace-preserving operation on the discarded pointer leaves the material unchanged.
    form = lambda x: (x-math.sqrt(x*x+4*t*t))/2
    for f, row in zip((-20.,0.,20.), rows):
        x = .1*d*f
        derivative = (form(x+1e-5)-form(x-1e-5))/2e-5
        assert abs(derivative-row['indirect_site_probability']) < 1e-8
    return {'input_fit_spin_molecule_Fig3':{'t_meV':t,'d_nm':d},
            'new_electrode_effective_spacing_nm':200,
            'site_marker_trace_distance_equal_priors':visibility,
            'one_marker':rows, 'energies_at_resonance_over_t_fit_box_meV':[2.2,2.6],
            'off_resonance_positive_field_energy_box_meV':[min(corners),max(corners)],
            'two_independent_markers_at_resonance_meV':copied['minimum_deposit_meV_at_specified_marker'],
            'two_readers_of_same_already_recorded_pointer_meV':rows[1]['minimum_deposit_meV_at_specified_marker']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    checking = parser.parse_args().check
    data = calculate()
    wire = json.dumps(data, indent=2) + '\n'
    target = HERE/'independent_results.json'
    if checking:
        assert data == json.loads(target.read_bytes())
    else:
        target.write_text(wire, encoding='utf8')
    print('1967 independent', hashlib.sha256(wire.encode()).hexdigest()[:12])
