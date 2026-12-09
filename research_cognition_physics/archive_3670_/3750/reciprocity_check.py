"""Exact wheel reflection, virtual-work reciprocity and numerical direct-force check."""
import argparse
import json
from math import pi
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def harmonic(signal, angles, order):
    return 2*np.mean(signal*np.exp(-1j*order*angles))


def responses(d, x, z, radius):
    angles=np.arange(8192)*2*pi/8192
    n=d['count']
    rotor=angles[:,None]+np.arange(n)[None,:]*2*pi/n
    xs=radius*np.sin(rotor)
    zs=radius*np.cos(rotor)
    dx, dz=x-xs,z-zs
    weights=d['G_SI_for_illustration']*d['particle_mg']*1e-6*d['source_each_kg']/(dx*dx+dz*dz)**1.5
    f=-np.sum(weights*dz,axis=1)
    torque=np.sum(weights*(dx*zs-dz*xs),axis=1)
    return harmonic(f,angles,n), harmonic(torque,angles,n)


def outputs():
    d=json.loads((HERE/'reciprocity_inputs.json').read_text(encoding='utf8'))
    n=d['count']
    a=d['proposed_peak_test_displacement_nm']*1e-9
    force=d['force_scale_for_design_aN']*1e-18
    rows=[]
    for radius in d['illustrative_radii_m']:
        h0,h1=d['heights_above_top_center_m']
        z0,z1=h0+radius,h1+radius
        for x in d['registered_offsets_m']:
            f0,_=responses(d,x,z0,radius)
            f1,_=responses(d,x,z1,radius)
            mirror,_=responses(d,-x,z0,radius)
            assert abs(mirror-np.conj(f0))<1e-12*abs(f0)
            step=1e-5
            tau_plus=responses(d,x,z0+step,radius)[1]
            tau_minus=responses(d,x,z0-step,radius)[1]
            derivative=(tau_plus-tau_minus)/(2*step)
            mismatch=abs(derivative-1j*n*f0)/abs(n*f0)
            assert mismatch<2e-8
            rows.append({"illustrative_radius_m":radius,"x_m":x,"height_complex_ratio_abs":abs(f1/f0),
                         "height_phase_change_deg":float(np.angle(f1/f0,deg=True)),
                         "slope_relative_error":float(mismatch)})
        f0,_=responses(d,0,z0,radius)
        f1,_=responses(d,0,z1,radius)
        assert (f1/f0).real>0 and abs((f1/f0).imag)<1e-13
    height_low, height_high = d['heights_above_top_center_m']
    nominal_bound=(height_low/height_high)**5
    box_bound=((height_low-0.02)/(height_high+0.02))**5
    for radius in [0.002,0.007,0.03,0.1,0.4,1.,2.]:
        f_low=responses(d,0,height_low+radius,radius)[0]
        f_high=responses(d,0,height_high+radius,radius)[0]
        assert nominal_bound - 2e-7 < abs(f_high/f_low) < 1
    return {"center_height_nominal_bound":nominal_bound,"center_height_box_bound":box_bound,
            "peak_torque_sideband_Nm":n*force*a/2,
            "max_cycle_work_J":pi*n*force*a,
            "mean_work_rate_W":pi*d['third_harmonic_hz']*force*a,
            "finite_wheel_checks":rows}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    actual=outputs()
    dest=HERE/'reciprocity_results.json'
    if args.check:
        saved=json.loads(dest.read_text(encoding='utf8'))
        for k in ['center_height_nominal_bound','center_height_box_bound','peak_torque_sideband_Nm','max_cycle_work_J','mean_work_rate_W']:
            assert np.isclose(actual[k],saved[k],atol=0,rtol=1e-12)
        assert len(actual['finite_wheel_checks'])==len(saved['finite_wheel_checks'])
        for real,ref in zip(actual['finite_wheel_checks'],saved['finite_wheel_checks']):
            assert real.keys()==ref.keys()
            for k in real:
                assert np.isclose(real[k],ref[k],atol=1e-10,rtol=1e-8)
        print('3750 wheel parity and reciprocal torque verified')
    else:
        dest.write_text(json.dumps(actual,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
