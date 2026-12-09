"""Two-component retarded response and measured thermal dipole accounts."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent


def bounds(v):
    return v[0]-v[1],v[0]+v[1]


def bulk(d):
    a,b = d['a_bohr'][0],d['a_cross_bohr'][0]
    vel=d['density_speed_mm_s'][0]*1.e-3
    r=math.sqrt((a-b)/(a+b))
    hbar=d['h_J_s']/(2*math.pi)
    mass=d['sodium_mass_u']*d['u_kg']
    q=d['proposed_q_per_um']*1.e6
    eps=hbar**2*q**2/(2*mass)
    speeds=np.array([vel,vel*r])
    energies=np.sqrt(eps**2+(hbar*q*speeds)**2)
    z=eps/energies
    residues=np.stack([np.ones((2,2)),np.array([[1,-1],[-1,1]])])*z[:,None,None]/4
    np.testing.assert_allclose(np.einsum('i,ijk->jk',energies/eps,residues),np.eye(2)/2,atol=1.e-13)
    # Independent propagation in the up/down basis before diagonalization.
    c2=(vel**2/(a+b))*np.array([[a,b],[b,a]])
    omega_sq=q*q*c2+(eps/hbar)**2*np.eye(2)
    vals,modes=np.linalg.eigh(omega_sq)
    omega=energies/hbar
    t=math.pi/omega[0]
    currents=modes@(np.cos(t*np.sqrt(vals))*(modes.T@np.array([1.,0.])))
    theory=.5*(np.cos(omega[0]*t)-np.cos(omega[1]*t))
    assert abs(theory-currents[1])<1.e-14
    return {'long_wave':{'speed_ratio':r,'same_component_spin_to_density_area':1/r,
             'equal_time_cross_over_auto':(r-1)/(r+1),
             'static_cross_over_auto':-b/a,'static_spin_over_density':1/r**2},
            'finite_q':{'q_per_um':q/1.e6,'wavelength_um':2*math.pi*1.e6/q,
             'frequencies_Hz':(omega/(2*math.pi)).tolist(),
             'residue_up_up_per_total_particle':residues[:,0,0].tolist(),
             'residue_down_up_per_total_particle':residues[:,1,0].tolist(),
             'probe_time_ms':t*1000,'coherent_component_current_fractions':currents.tolist(),
             'cross_f_sum_in_units_of_epsilon':0.}}


def thermal(d):
    A,B=d['fava_A'],d['fava_B']
    f=A['condensed_fraction']
    ratio=A['thermal_to_condensed_amplitude_unsigned']
    projection=lambda r:f-(1-f)*r
    g=B['condensed_fraction']
    P,Q=B['condensed_static_spin_polarizability'],B['thermal_static_spin_polarizability']
    box=[g*p+(1-g)*t for p in bounds(P) for t in bounds(Q)]
    tot=g*P[0]+(1-g)*Q[0]
    measured=B['condensed_frequency_over_trap'][0]
    alt=1/measured**2
    x=B['moment_cutoff_over_trap']
    return {'A_total_coherent_spin_dipole_over_condensate':projection(ratio[0]),
            'A_width_box':[projection(bounds(ratio)[1]),projection(bounds(ratio)[0])],
            'A_wrong_same_phase':f+(1-f)*ratio[0],
            'B_static_total':tot,'B_static_total_box':[min(box),max(box)],
            'B_frequency_for_a_saturating_single_pole':1/math.sqrt(tot),
            'B_static_if_condensed_frequency_saturates_all':alt,
            'B_max_fraction_total_fsum_below_cutoff_central':tot*x*x,
            'B_max_fraction_using_upper_static_box':max(box)*x*x}


def calc(d):
    c=d['coherent_spin_transfer']
    rabi=[{'rabi_Hz':f,'plasma_Hz':p,'isolated_line_per_particle_if_saturated':f/p,
           'max_area_in_window_all_spectral_distributions':f/(p*(1-c['fractional_half_width']))}
          for f,p in c['rabi_and_plasma_hz']]
    return {'bulk':bulk(d['sodium_spectrum']),'thermal_data':thermal(d),'coherent_q0_spin':rabi}


def rounded(v):
    if isinstance(v,dict):
        return {k:rounded(x) for k,x in v.items()}
    if isinstance(v,list):
        return [rounded(x) for x in v]
    return round(float(v),9)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    out=ROOT/'results.json'
    result=rounded(calc(json.loads((ROOT/'inputs.json').read_text(encoding='utf-8'))))
    if args.check:
        assert json.loads(out.read_text(encoding='utf-8'))==result
        print('3136: two signed residues, cross recoil, thermal accounts and coherent-window bounds checked')
    else:
        out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')

