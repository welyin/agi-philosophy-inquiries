"""Predict the PLL phase from fluorescence and an amplitude-only calibration."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
DEG = np.pi / 180
EV_J = 1.602176634e-19


def cross_readout(data, relative_shift=0.0, force_lag=0.0):
    detuning, intensity, rms, _, phase, _ = data.T
    edge = np.abs(detuning) >= 4
    core = np.abs(detuning) <= 3
    background_phase = float(phase[edge].mean())
    angle = (background_phase + relative_shift) * DEG
    source = intensity * np.exp(1j * force_lag)
    carrier = np.exp(1j * angle)
    basis = np.column_stack((np.full(detuning.size, carrier), detuning * carrier, source))
    # Fit only the magnitude |Z|; off-line amplitude may drift across the scan.
    pars = np.array([rms[edge].mean(), 0.0, 0.5])
    for _ in range(8):
        z = basis @ pars
        jac = (basis * (z.conj() / np.abs(z))[:, None]).real
        step = np.linalg.lstsq(jac, rms - abs(z), rcond=None)[0]
        pars += step
        if np.linalg.norm(step) < 1e-12:
            break
    pred = np.angle(basis @ pars) / DEG
    pred -= pred[edge].mean()
    observed = phase - background_phase
    middle = detuning == 0
    rmse = lambda x: float(np.sqrt(np.mean(x[core]**2)))
    return {
        'six_off_line_phase_deg': background_phase,
        'fitted_background_pm': pars[0],
        'fitted_background_slope_pm_per_GHz': pars[1],
        'exciton_component_per_unit_fluorescence_pm': pars[2],
        'center_phase_prediction_deg': pred[middle].item(),
        'center_phase_observed_deg': observed[middle].item(),
        'phase_RMSE_13_inner_deg': rmse(pred-observed),
        'common_phase_null_RMSE_13_inner_deg': rmse(observed),
        'center_reported_phase_SE_deg': float(data[middle,5].item()),
    }


def archive_check(record, source):
    with source.open('rb') as handle:
        assert hashlib.md5(handle.read()).hexdigest() == record['source_zip_md5']
    with zipfile.ZipFile(source) as z:
        extracted = {}
        for field,(member,sha) in record['exports'].items():
            raw = z.read(member)
            assert hashlib.sha256(raw).hexdigest() == sha
            extracted[field] = np.loadtxt(io.BytesIO(raw), encoding='latin1')
        reduced = extracted['response'][:,[0,1,3,4,5,6]].copy()
        reduced[:,2:4] *= 1e12
        assert np.array_equal(np.round(reduced,8), record['response'])
        assert np.array_equal(np.round(extracted['splitting'],8), record['splitting'])


def calculate(record):
    x, energy = np.array(record['splitting']).T
    data = np.array(record['response'])
    assert len(x) == 30 and len(data) == 21 and np.all(np.diff(x)>0)
    # Independently excited mechanical motion: use the same through-origin law
    # both for all rows and for a cut by acquisition order (smaller amplitudes).
    slope = lambda a,b: float(a @ b / (a @ a))
    full_slope = slope(x,energy)
    low_slope = slope(x[:15],energy[:15])
    mech = record['mechanical_parameters']
    omega = 2*np.pi*mech['frequency_kHz']*1e3
    stiffness = mech['mass_pg']*1e-15 * omega**2
    force_n = full_slope * 1e3 * EV_J
    # On half-cycle: p=1/2. The Fourier rms of a 0->1/2 square is 1/(pi sqrt(2)).
    max_rms_pm = force_n / stiffness * mech['Q'] / (np.pi*np.sqrt(2))*1e12
    life_lag = -np.arctan(omega*mech['exciton_lifetime_ns_nominal']*1e-9)
    result = cross_readout(data)
    assert 0 < result['exciton_component_per_unit_fluorescence_pm'] < max_rms_pm
    assert result['phase_RMSE_13_inner_deg'] < result['common_phase_null_RMSE_13_inner_deg']
    return {
        'spectroscopy': {
            'slope_microeV_per_nm': full_slope,
            'slope_low_15_only': low_slope,
            'heldout_15_high_splittings_RMSE_microeV': np.sqrt(np.mean((low_slope*x[15:] - energy[15:])**2)),
            'force_excited_minus_ground_magnitude_fN': force_n*1e15,
            'stiffness_N_per_m': stiffness,
            'unit_population_equilibrium_shift_fm': force_n/stiffness*1e15,
            'unit_efficiency_square_drive_rms_pm': max_rms_pm,
        },
        'amplitude_to_phase': result,
        'inferred_effective_efficiency': result['exciton_component_per_unit_fluorescence_pm']/max_rms_pm,
        'center_prediction_deg_with_minus_plus_5deg_angle': [
            cross_readout(data,relative_shift=angle)['center_phase_prediction_deg']
            for angle in (-mech['photothermal_phase_uncertainty_deg'],mech['photothermal_phase_uncertainty_deg'])],
        'one_ns_first_order_lag_deg': life_lag / DEG,
        'center_prediction_deg_with_first_order_lag': cross_readout(data,force_lag=life_lag)['center_phase_prediction_deg'],
    }


def rounded(d):
    if isinstance(d,dict):
        return {k:rounded(v) for k,v in d.items()}
    if isinstance(d,list):
        return [rounded(x) for x in d]
    return round(float(d),8)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--source',type=Path,help='author distribution from Zenodo 4118790')
    args=parser.parse_args()
    inputs=json.loads((HERE/'inputs.json').read_text(encoding='utf-8'))
    if args.source:
        archive_check(inputs,args.source)
    results=rounded(calculate(inputs))
    saved=HERE/'results.json'
    if args.check:
        assert results==json.loads(saved.read_text(encoding='utf-8'))
        print('3180 OK: spectral slope, amplitude-only source, held-out phase'+
              (', both author tables verified' if args.source else ''))
    else:
        saved.write_text(json.dumps(results,indent=2)+'\n',encoding='utf-8')
