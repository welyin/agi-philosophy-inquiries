"""Signed causal return and an independent work measurement of the mixed mass term."""
import argparse
from fractions import Fraction
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
STAGE = HERE.parent


def scalar_tail(mass, proper_interval):
    # Inside the future cone: -m J1(ms)/(4 pi s), evaluated by its convergent series.
    term = 0.5 * mass**2
    total = term
    for j in range(1, 26):
        term *= -(mass*proper_interval)**2 / (4*j*(j+1))
        total += term
    return -total/(4*math.pi)


def matrix_tail(matrix, proper_interval):
    values, axes = np.linalg.eigh(matrix)
    return (axes*np.array([scalar_tail(math.sqrt(w), proper_interval) for w in values])) @ axes.T


def stress(matrix, field, derivatives):
    eta = np.diag([-1., 1., 1., 1.])
    gram = derivatives.T@derivatives
    return gram - eta*(np.trace(eta@gram) + field@matrix@field)/2


def calculate():
    def load(directory, file):
        return json.loads((directory/file).read_bytes())
    archived = load(STAGE.parent/'archive_1281_1287'/'1287', 'results.json')
    info = archived['parameters']
    base = np.array([[float(Fraction(s)) for s in row] for row in info['mass_squared_matrix']])
    a, b = [float(Fraction(s)) for s in info['time_window']]
    separation, radius = [float(Fraction(info[s])) for s in ('support_center_separation', 'support_radius')]
    k = load(STAGE/'1865', 'results.json')['static']['K']
    gap = load(STAGE/'1859', 'results.json')['source']['single_X_energy']
    signs = np.diag([1., -1.])
    mean_energy_floor = 5/(32*math.pi)
    echo = {}
    work = {}
    # Two canonically normalized field offsets with the same real profile and unit norm.
    gradient_cost = 3*math.pi**2
    amplitude_sq = gap/(gradient_cost+4)
    for material_sign in [1, -1]:
        rotation = np.eye(2) if material_sign == 1 else signs
        local = rotation @ base @ rotation.T / k**2
        assert np.allclose(k*np.sqrt(np.linalg.eigvalsh(local)), [1,2])
        for t in np.linspace(a,b,6):
            for r in np.linspace(separation-2*radius, separation+2*radius,6):
                s = math.sqrt(t*t-r*r)
                transfer = matrix_tail(base,s)
                dilation = matrix_tail(local, k*s)
                assert np.allclose(k*k*dilation, rotation@transfer@rotation.T, rtol=0, atol=2e-15)
                assert mean_energy_floor <= material_sign*k*k*dilation[1,0] <= 1/(4*math.pi)
        for w in [[0,1,0],[1,0,1],[-2,3,1]]:
            values, axes = np.linalg.eigh(local)
            spatial = np.array(w)/k
            ca = np.sqrt(np.linalg.eigvalsh(base) + np.dot(w,w))
            assert np.allclose(k*np.sqrt(values + np.dot(spatial,spatial)), ca)
            # Independent Fourier evolution instead of the coordinate-space kernel.
            omega = np.sqrt(values + np.dot(spatial,spatial))
            propagator = (axes*(np.sin(omega*k*.48)/omega))@axes.T
            va, ua = np.linalg.eigh(base)
            pa = (ua*(np.sin(ca*.48)/ca))@ua.T
            assert np.allclose(propagator/k, rotation@pa@rotation.T)
        field = np.array([.7,-.2])
        derivative = np.array([[.1,.4,-.3,.2],[-.2,.31,.7,-.9]])
        assert np.allclose(k**4*stress(local,rotation@field/k,rotation@derivative/k**2),
                           stress(base,field,derivative))
        pair_energy = {}
        for second in [1,-1]:
            offset = np.array([1.,second])
            # The normalized profile at b is K^(-3/2) times the original.
            local_cost = k*amplitude_sq*(gradient_cost/k**2 + offset@local@offset/2)
            pair_energy[str(second)] = local_cost
            assert k*local_cost <= gap+1e-13
        signed_work = pair_energy['1']-pair_energy['-1']
        assert np.isclose(signed_work, -3*material_sign*amplitude_sq/k)
        work[str(material_sign)] = {s:round(v,12) for s,v in pair_energy.items()}
        for detector_sign in [1,-1]:
            key = f'{material_sign},{detector_sign}'
            echo[key] = [material_sign*detector_sign, int(np.sign(-signed_work))]
    assert len(set(tuple(v) for v in echo.values())) == 4
    old_gap = Fraction(5,131072)
    cost_contrast = 3*amplitude_sq/k
    return {
        'static_K':k, 'old_mean_echo_bounds_inner_units':[mean_energy_floor,1/(4*math.pi)],
        'old_probability_contrast_floor':str(old_gap),
        'signed_record_contrast_margin_if_each_probability_error_is_one_in_a_million':float(old_gap)-2e-6,
        'outer_probe_support_radius_and_separation':[radius*k,separation*k],
        'outer_receiver_time_window':[a*k,b*k],
        'local_work_positive_negative_preparation_by_material_sign':work,
        'contrast_abs_outer_local_energy':round(cost_contrast,12),
        'contrast_margin_two_local_energy_errors_0p001':round(cost_contrast-.002,12),
        'lookup_echo_and_oriented_work_by_material_detector_sign':echo,
        'largest_mean_probe_prep_equals_one_local_redshifted_payment':round(gap/k,12),
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    data = calculate()
    output = HERE/'independent_results.json'
    if args.check:
        assert json.loads(output.read_bytes())==data
        print('1867 independent PASS')
    else:
        output.write_text(json.dumps(data, indent=2)+'\n',encoding='utf-8')
