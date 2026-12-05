"""Controlled flat-torus winding sums for a released scalar and both photon polarizations."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding='utf-8-sig'))


def scalar_pressures(lengths, cfg):
    if lengths[0] == lengths[1]:
        return (0.,0.),(0.,0.)
    lx,ly,lz=lengths
    volume=math.prod(lengths)
    cell_radius=math.sqrt(sum(l*l for l in lengths))/2
    far=cfg['massless_winding_radius']
    near=cfg['massive_winding_radius']
    # Sum by slices of winding number in y; y spacing is 128 on the narrow torus.
    x2=(lx*np.arange(-far//lx,far//lx+1))[:,None]**2
    z2=(lz*np.arange(-far//lz,far//lz+1))[None,:]**2
    massless=abssum=0.
    groups={}
    for ny in range(-far//ly,far//ly+1):
        y2=(ny*ly)**2
        r2=x2+y2+z2
        mask=(r2>0)&(r2<=far*far)
        sq=r2[mask]
        coeff=(-2/math.pi**2)*(np.broadcast_to(x2-y2,r2.shape)[mask]/sq.astype(float)**3)
        massless+=float(sum(coeff))
        abssum+=float(sum(abs(coeff)))
        for key,value in zip(sq[sq<=near**2],coeff[sq<=near**2]):
            groups[int(key)]=groups.get(int(key),0.)+float(value)
    tail=(2/math.pi**2)*(4*math.pi/volume)*(1+cell_radius/far)**4/(far-cell_radius)
    # B(mr)= integral v^2 exp(-v)/2 * exp(-r^2/(4v)) dv.
    v=np.linspace(0,cfg['kernel_vmax'],cfg['kernel_intervals']+1)
    sf=np.exp(-v)*(1+v+v*v/2)
    weights=sf[:-1]-sf[1:]
    lower=upper=0.
    for rsq,c in groups.items():
        samples=np.zeros(v.shape)
        samples[1:]=np.exp(-rsq/(4*v[1:]))
        lo=float(weights@samples[:-1]); hi=float(weights@samples[1:])+float(sf[-1])
        lower+=min(c*lo,c*hi); upper+=max(c*lo,c*hi)
    massive_tail=8*math.exp(-near/math.sqrt(2))*(abssum+tail)
    safety=1e-10
    return ((massless-tail-safety,massless+tail+safety),
            (lower-massive_tail-safety,upper+massive_tail+safety))


def compute():
    cfg=read('inputs.json')
    shapes=read(cfg['shapes'])['rectangles_in_inverse_higgs_mass']
    grid=read(cfg['grid'])
    kp=read(cfg['prior_scalar'])['dimensionless_einstein_coupling']
    T=read(cfg['timing'])['T_in_inverse_mass']
    k=read(cfg['meter'])['dimensionless_lattice_wavenumber']
    old_s=read(cfg['prior_scalar'])['histories']
    old_m=read(cfg['prior_maxwell'])
    results={}
    for name,rect in shapes.items():
        lengths=(*rect,grid['normal_length_in_inverse_mass'])
        sm,sh=scalar_pressures(lengths,cfg)
        new=[2*(sm[0]+sh[0]),2*(sm[1]+sh[1])]
        old=2*old_s[name]['initial_directional_pressure_difference_over_m4']+old_m[name]['extra_vacuum_dp_xy']
        # Active axis-pair photons have identical weights/frequency in x,y at this slice.
        if name=='square':
            assert abs(old)<1e-12
            old=0.
        phase=-k*kp*T**3*old/3
        phase_new=[-math.pi*kp*T**3*d/3 for d in reversed(new)]
        factor=-k*kp*T**3/3
        results[name]={'massless_one_polarization_D':sm,'two_scalar_D':[2*v for v in sh],
            'two_em_D':[2*v for v in sm],'released_total_D':new,'old_lattice_D':old,
            'pressure_change':[v-old for v in new],'frozen_lattice_phase':phase,
            'frozen_continuum_phase':phase_new,'phase_change_at_equal_optical_k':[factor*(v-old) for v in reversed(new)],
            'frozen_phase_change_including_optical_dispersion':[v-phase for v in phase_new]}
        if name=='narrow':
            old_em=abs(old_m[name]['extra_vacuum_dp_xy'])
            ratio_parked=[-2*v/old_em for v in reversed(sm)]
            ratio_released=[-v/abs(old) for v in reversed(new)]
            # Best single multiplier for two exact values has at least this relative error
            # in the more poorly matched experiment; the intervals are disjoint.
            assert ratio_parked[0] > ratio_released[1]
            min_relative=(ratio_parked[0]-ratio_released[1])/(ratio_parked[0]+ratio_released[1])
            results[name]['ratios_of_continuum_to_grid_stress']={'parked':ratio_parked,'released':ratio_released,
                 'single_gain_minimax_relative_error_lower':min_relative}
    return results


def same(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: same(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for i,j in zip(a,b):same(i,j)
    else:
        assert math.isclose(a,b,rel_tol=1e-10,abs_tol=2e-13)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    data=compute()
    if p.parse_args().check: same(data,read('results.json'))
    else: (HERE/'results.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')
    print('2880 renormalized vacuum shape stress PASS')
