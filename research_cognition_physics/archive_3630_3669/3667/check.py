"""Coax TEM shape work, stress readout and resonant transfer with a finite pump."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
P=json.loads((HERE/'inputs.json').read_text(encoding='utf8'))
ZV=P['vacuum_impedance_ohm']
C=P['vacuum_speed_m_per_s']
HBAR=P['planck_J_s']/(2*math.pi)
MU=ZV/C
EPS=1/(ZV*C)


def line(a,b):
    h=math.log(b/a)
    car=2*math.pi*EPS/h
    ind=MU*h/(2*math.pi)
    return {'impedance_ohm':math.sqrt(ind/car),'C_F_per_m':car,'inductance_H_per_m':ind,
            'stiffness_inverse_H_per_m':1/ind,'annulus_area_mm2':math.pi*(b*b-a*a)}


def geometry(a,b,ratio,route):
    if route=='outer_only':
        return a,math.sqrt(a*a+ratio*(b*b-a*a))
    if route=='fixed_gap':
        total=ratio*(a+b)
        gap=b-a
        return (total-gap)/2,(total+gap)/2
    if route=='similar':
        return math.sqrt(ratio)*a,math.sqrt(ratio)*b
    raise ValueError(route)


def slope(a,b,route):
    h=math.log(b/a)
    if route=='outer_only':
        return -(1-(a/b)**2)/(2*h)
    if route=='fixed_gap':
        x=(b-a)/(b+a)
        return x/((1-x*x)*math.atanh(x))
    return 0.


def modes(a,b,route):
    sigma=slope(a,b,route)
    length=P['model_length_m']
    scale=P['actuator_scale_m']
    om=math.pi*C/length
    mass=P['hypothetical_mode_mass_kg']
    dz=1/4096
    z=(np.arange(4096)+.5)*dz
    mask=2/3*np.sin(np.pi*z)**2*(1-.5*np.cos(2*np.pi*z))
    fourier=[float(np.mean(mask*np.cos(j*np.pi*z))) for j in range(9)]
    assert np.allclose([fourier[0],fourier[2],fourier[4],fourier[6]],[5/12,-1/4,1/24,0])
    # Compare local Maxwell tractions on both conductors with oscillator energies.
    # Each standing-mode energy is normalized to one joule for this check.
    delta=1e-6
    a1,b1=geometry(a,b,math.exp(delta),route)
    a2,b2=geometry(a,b,math.exp(-delta),route)
    da=(a1-a2)/(2*delta)
    db=(b1-b2)/(2*delta)
    forces=[]
    for j in (1,2,3):
        e_density=np.sin(j*math.pi*z)**2
        b_density=np.cos(j*math.pi*z)**2
        pressure_work=np.mean(mask*(e_density-b_density))*(da/a-db/b)/math.log(b/a)
        expected=-sigma*fourier[2*j]
        assert abs(pressure_work-expected)<2e-10
        forces.append(expected*HBAR*j*om/scale)
    qzp=math.sqrt(HBAR/(4*mass*om))
    azp=qzp/scale
    g_pair=azp*sigma*om*fourier[0]*math.sqrt(6)/2
    g_convert=azp*sigma*om*math.sqrt(3)*fourier[4]
    result={'per_added_Fock_photon_force_N':forces,'zero_point_handle_length_m':qzp,
            'stimulated_pair_angular_rate_per_s':g_pair,'mode_conversion_angular_rate_per_s':g_convert}
    if sigma:
        total=math.hypot(g_pair,g_convert)
        pulse=math.pi/(2*total)
        h=np.array([[0,g_pair,g_convert],[g_pair,0,0],[g_convert,0,0]])
        eigen,vec=np.linalg.eigh(h)
        populations=abs((vec*np.exp(-1j*eigen*pulse))@vec[0,:])**2
        assert np.allclose(populations,[0,50/51,1/51],atol=2e-14)
        result.update({'conditional_resonant_populations':populations.tolist(),
                       'ideal_first_complete_transfer_s':pulse,
                       'inverse_coherence_time_ceiling_per_s':1/pulse})
    return result


def compute():
    out={}
    source=P['metrology']
    for name,(inner,outer) in source['inner_and_outer_bore'].items():
        u,v=source['diameter_standard_uncertainties']
        out[name]={'ideal_vacuum_prediction':line(inner/2,outer/2),
                   'diameter_one_width_box_ohm':[line((inner+u)/2,(outer-v)/2)['impedance_ohm'],
                                                line((inner-u)/2,(outer+v)/2)['impedance_ohm']]}
    a,b=[d/2 for d in source['inner_and_outer_bore'][P['source_serial']]]
    base=line(a,b)
    trajectories={}
    for route in ('outer_only','fixed_gap','similar'):
        a1,b1=geometry(a,b,P['area_ratio'],route)
        new=line(a1,b1)
        assert math.isclose(new['annulus_area_mm2']/base['annulus_area_mm2'],P['area_ratio'])
        assert math.isclose(1/math.sqrt(new['C_F_per_m']*new['inductance_H_per_m']),C)
        trajectories[route]={'radii_mm':[a1,b1],'end_Z_ohm':new['impedance_ohm'],
                             'end_K_over_start_K':base['impedance_ohm']/new['impedance_ohm'],
                             'log_area_slope_K':slope(a,b,route),'mode_readouts':modes(a,b,route)}
    a3=a+P['constant_area_inner_motion_mm']
    b3=math.sqrt(b*b-a*a+a3*a3)
    x=P['thin_annulus_x']
    return {'vacuum_models_of_measured_geometries':out,'deformation_paths':trajectories,
            'fixed_area':{'end_radii_mm':[a3,b3],'end_Z_ohm':line(a3,b3)['impedance_ohm']},
            'thin_gap':{'K_over_flat':x/math.atanh(x),'log_area_slope_K':x/((1-x*x)*math.atanh(x)),
                        'slope_upper_bound':1/(1-x*x)},'fundamental_Hz':C/(2*P['model_length_m'])}


def clean(data):
    if isinstance(data,dict):
        return {k:clean(v) for k,v in data.items()}
    if isinstance(data,list):
        return [clean(v) for v in data]
    if isinstance(data,float):
        return float(format(data,'.12g')) if abs(data)>1e-35 else 0.
    return data


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--check',action='store_true')
    answer=clean(compute())
    dest=HERE/'results.json'
    if ap.parse_args().check:
        if json.loads(dest.read_text(encoding='utf8'))!=answer:
            raise SystemExit('3667 results mismatch')
        print('3667 checks passed')
    else:
        dest.write_text(json.dumps(answer,indent=2)+'\n',encoding='utf8')
