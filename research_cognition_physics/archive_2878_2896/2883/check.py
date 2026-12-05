"""State-dependent shear and test-radar response from the same recorded KG displacement."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding='utf-8-sig'))


def compute():
    cfg=read('inputs.json')
    op=read(cfg['operation'])
    earlier=read(cfg['postpulse_state'])
    Lx,Ly=read(cfg['torus'])['rectangles_in_inverse_higgs_mass']['narrow']
    Lz=read(cfg['geometry'])['normal_length_in_inverse_mass']
    V=Lx*Ly*Lz
    w,lam=op['width'],op['early_strength']
    later=max(op['anchor_times'])
    assert (w,lam,later)==(cfg['source_w'],cfg['pulse_lambda'],cfg['second_anchor'])
    bank=earlier['one_early_field_work_over_m']
    assert bank==lam**2/8
    g=read(cfg['gravitational_units'])
    kap=g['dimensionless_einstein_coupling']
    ts=g['proper_time_seconds']
    h=cfg['h']
    ell=cfg['mirror_distance']
    T=2*h+2*ell
    assert T<later and ell<Lx/2 and 2*ell<h
    cut=cfg['spectral_cut']
    n=np.arange(-cut,cut+1,dtype=float)
    k=2*np.pi*n/Ly
    om=np.hypot(1.,k)
    norm=151*Ly/(315*w)
    p=np.sinc(n*w/Ly)**8/norm
    ew=lam**2/(4*V)*p*k*k/(om*om)
    def sinc(v):
        return np.sinc(v/np.pi)
    endpoint_check=float(ew@(np.sin(om*later)**2))
    assert math.isclose(endpoint_check,-earlier['times'][str(float(later))]['early_delta_p_x_minus_y_over_m4'],
                        rel_tol=1.e-9)
    hinc=float(ew@(T/2*(1-sinc(2*om*T))))
    radar=float(ew@(ell*h*h*(1-sinc(om*h)**2*sinc(2*om*ell)*np.cos(2*om*(h+ell)))))
    weight_tail=2*(Ly/(np.pi*w))**8/(7*cut**7*norm)
    source_tail=lam**2/(4*V)*weight_tail
    assert 0<hinc and 0<radar
    clock=ts*kap*radar
    # A positive, even compact smooth mollifier changes the normalized spectral weights.
    eps=cfg['optional_smooth_radius_inverse_mass']
    weight_error=2*eps**2 * 210/(151*w*w)
    return {'mean_donor_debit_over_mass':bank,'proper_time_unit_s':ts,'kappa':kap,
            'mode_weight_omitted_upper':weight_tail,'postpulse_p_y_minus_x_at_8':endpoint_check,
            'H_increment_over_kappa':hinc,'H_integral_tail_over_kappa_upper':T*source_tail,
            'dimensionless_JH_increment_first_response':kap*hinc,
            'physical_JH_increment_per_s_first_response':kap*hinc/ts,'radar_curvature_over_kappa':radar,
            'radar_tail_over_kappa_upper':2*ell*h*h*source_tail,
            'dimensionless_radar_first_response':kap*radar,'radar_first_response_s':clock,
            'individual_duration_systematic_s_sufficient_equal_allocation':clock/32,
            'last_return_in_inverse_mass_units':T,
            'smooth_alternative_weight_l1_upper':weight_error,
            'smooth_alternative_radar_coefficient_change_upper':2*ell*h*h*lam**2/(4*V)*weight_error}


def agree(x,y):
    assert x.keys()==y.keys()
    for k,v in x.items():assert math.isclose(v,y[k],rel_tol=2e-12,abs_tol=0.),k


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    result=compute()
    if p.parse_args().check:agree(result,read('results.json'))
    else:(HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print('2883 signed donor/shear/radar response PASS')
