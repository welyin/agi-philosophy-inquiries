"""Two independent power balances for a cavity with measured material modulation."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
H=6.62607015e-34


def bunching(depth, radius):
    l=np.arange(-radius,radius+1)
    B=np.diag(np.full(len(l),.5))+np.diag(np.full(len(l)-1,.25),1)+np.diag(np.full(len(l)-1,.25),-1)
    _,states=np.linalg.eigh(np.diag((2*l)**2)+depth*B)
    return float(states[:,0]@B@states[:,0])


def optical_case(cfg, item):
    kappa=2*np.pi*cfg['cavity_field_halfwidth_Hz']
    pump_offset=kappa*item['empty_detuning_over_kappa']
    per_atom=2*np.pi*cfg['per_atom_per_photon_shift_Hz']
    total=per_atom*item['atoms_nominal']
    B0=bunching(item['lattice_depth_Erec'],12)
    assert abs(B0-bunching(item['lattice_depth_Erec'],18))<1e-13
    det=pump_offset-total*B0
    omega=2*np.pi*cfg['observed_bloch_hz_approx']
    lam=cfg['lattice_wavelength_nm']*1e-9
    rec=H/(2*cfg['rubidium_mass_kg_rounded']*lam**2)
    n0=item['lattice_depth_Erec']*rec/cfg['per_atom_per_photon_shift_Hz']
    eta=np.sqrt(n0*(kappa**2+det**2))
    b=cfg['test_bunching_modulation_amplitude']
    suscept=2*total*det/((kappa-1j*omega)**2+det**2)
    ratio=((kappa**2+(det-omega)**2)/(kappa**2+(det+omega)**2))
    # Finite Fourier solution of the original amplitude equation in the pump frame.
    def solve(nm, modulation=b, detuning=det):
        m=np.arange(-nm,nm+1)
        coupling=np.full(2*nm,1j*total*modulation/2)
        A=np.diag(kappa-1j*(detuning+m*omega))+np.diag(coupling,1)+np.diag(coupling,-1)
        drive=np.zeros(len(m));drive[nm]=eta
        return m,np.linalg.solve(A,drive)
    m,a=solve(12)
    _,a16=solve(16)
    assert max(abs(a16[4:-4]-a))<1e-10
    counts=2*kappa*abs(a)**2
    phase=2*np.pi*np.arange(256)/256
    field=np.exp(-1j*np.outer(phase,m))@a
    n=abs(field)**2
    # Matter work/h per period = -(C/2pi) integral n dB.
    mechanical=float(total*b*np.mean(n*np.sin(phase)))
    optical=float(-m@counts)
    linear=float(np.pi*b*b*(total/(2*np.pi))*n0*suscept.imag)
    assert np.isclose(mechanical,optical,rtol=1e-10)
    alternative=2*pump_offset/total-B0
    _,conjugated=solve(12,modulation=-b,detuning=-det)
    reversed_field=np.exp(-1j*np.outer(phase,m))@conjugated
    np.testing.assert_allclose(reversed_field,np.conj(field),rtol=1e-12,atol=1e-12)
    reversed_work=float(-m@(2*kappa*abs(conjugated)**2))
    assert abs(reversed_work+optical)<1e-7
    branches={'conjugate_B_range':[alternative-b,alternative+b],
              'within_density_bounds':bool(0<=alternative-b and alternative+b<=1),
              'reversed_work_over_h_Hz':reversed_work}
    return {'intensity_only_conjugate_branch':branches,'B0_model':B0,'B_for_resonance':pump_offset/total,'detuning_in_kappa':det/kappa,
            'baseline_photons_inferred':n0,'linear_relative_intensity_gain':float(abs(suscept)),
            'linear_phase_lag_deg_signed':float(np.angle(suscept,deg=True)),
            'linear_blue_red_photon_ratio':ratio,
            'full_blue_red_first_band_ratio':float(counts[13]/counts[11]),
            'blue_red_fluxes_per_s':[float(counts[13]),float(counts[11])],
            'predicted_matter_work_over_h_per_period_Hz':mechanical,
            'source_sideband_balance_over_h_per_period_Hz':optical,
            'linear_work_over_h_per_period_Hz':linear,
            'matter_work_per_atom_over_h_Hz':mechanical/item['atoms_nominal']}


def run():
    cfg=json.loads((HERE/'inputs.json').read_text(encoding='utf8'))
    d=.5e-9*cfg['lattice_wavelength_nm'];f=cfg['observed_bloch_hz_approx']
    return {'net_force_magnitude_inferred_N':H*f/d,'net_acceleration_magnitude_inferred_m_s2':
            H*f/(d*cfg['rubidium_mass_kg_rounded']),'oscillation_time_us':1e6/f,
            'independent_cavity_intensity_lifetime_us':1e6/(4*np.pi*cfg['cavity_field_halfwidth_Hz']),
            'test_cases':{v['name']:optical_case(cfg,v) for v in cfg['settings_from_preprint_figure2_caption']}}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    ans=run(); path=HERE/'results.json'
    if args.check:
        saved=json.loads(path.read_text(encoding='utf8'))
        def compare(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for k in a: compare(a[k],b[k])
            else: np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-28)
        compare(ans,saved)
        print("3870 verified: force, two detunings, optical counts and matter work")
    else:path.write_text(json.dumps(ans,indent=2)+'\n',encoding='utf8')
