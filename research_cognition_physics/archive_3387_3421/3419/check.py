"""Torque from transverse flux and the difference of the two strain derivatives."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def kernels(angle, d, grid):
    # Positive square root at real angle, analytic continuation only for differentiation.
    c, s = np.cos(angle), np.sin(angle)
    f = 2*(c*np.sin(grid)-s*np.sin(3*grid))
    g = 2*(c*np.cos(grid)-3*s*np.cos(3*grid))
    xx, yy, zz = np.ix_(f*f, f*f, f*f)
    gx, gy, _ = np.ix_(g*g, g*g, g*g)
    electric = magnetic = 0.
    for u in [(math.sqrt(5)+1)/2, (math.sqrt(5)-1)/2]:
        m = d*u*(c+s)
        w = m*m+xx+yy+zz
        common = gy/(4*w*np.sqrt(w))
        electric += np.mean(common*(1-yy/w))
        magnetic += np.mean(common*gx*(1-5*xx*yy/w**2))
    material_speed = 4*(c-3*s)**2
    field_speed = magnetic/electric
    return np.array([material_speed, field_speed, electric, magnetic])


def finite_field(angle, d, grid, q, straight):
    c, s = math.cos(angle), math.sin(angle)
    masses = [(math.sqrt(5)+1)*d*(c+s)/2, (math.sqrt(5)-1)*d*(c+s)/2]
    r = -math.tan(angle)
    channels = straight.response(r,c,masses,grid)['channels_heavy_light']
    return straight.finite_wave(r,c,masses,grid,channels,q)['static_K_over_qhat_squared']


def compute(cfg):
    mat = json.loads((HERE/cfg['material']).read_text(encoding='utf8'))[-1]['root']
    spec = importlib.util.spec_from_file_location('straight', HERE/cfg['straight_kernel'])
    straight = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(straight)
    angle = mat['angle']
    d = mat['internal_ratio']
    stiff = mat['stiffness_per_site']
    rows = []
    for size in cfg['meshes']:
        grid = np.pi*((np.arange(size)+0.5)/size-0.5)
        speed, _, eps, mag = kernels(angle,d,grid)
        h = cfg['complex_step']
        ds, dg, de, dm = kernels(angle+1j*h,d,grid).imag/h
        step = 2e-5
        symmetric = (kernels(angle+step,d,grid)-kernels(angle-step,d,grid))/(2*step)
        assert np.max(abs(symmetric-np.array([ds,dg,de,dm]))) < 3e-7
        disp = -dm/(2*stiff)
        rows.append({'mesh':size, 'speed_squared':speed, 'matter_speed_squared_slope':ds,
                     'field_speed_squared_slope':dg,'electric_slope':de,'magnetic_slope':dm,
                     'clamped_residual_slope':dm-speed*de-ds*eps,
                     'log_squared_speed_ratio_slope':(dg-ds)/speed,
                     'angle_shift_over_B2':disp, 'relaxation_energy_over_B4':-dm**2/(8*stiff),
                     'field_stored_energy_over_B2':mag/2,
                     'angle_only_log_squared_speed_ratio_change_over_B2':disp*(dg-ds)/speed})
        if size == cfg['meshes'][-1]:
            offsets = []
            for sign in [-1,1]:
                delta = sign*cfg['angle_control']
                sm, sg, _, _ = kernels(angle+delta,d,grid)
                offsets.append({'angle_offset':delta,'matter_squared_speed':sm,
                                'field_squared_speed':sg,'relative_mismatch':sg/sm-1})
            rows[-1]['angle_holdouts'] = offsets
            waves = []
            for q in cfg['static_wavevector']:
                m = finite_field(angle,d,grid,q,straight)
                mp = (finite_field(angle+step,d,grid,q,straight)
                      -finite_field(angle-step,d,grid,q,straight))/(2*step)
                waves.append({'q':q,'static_K_over_qhat2':m,'angle_derivative':mp,
                              'angle_shift_over_mean_square_plaquette_flux':-mp/(2*stiff)})
            rows[-1]['static_finite_wavelength_controls'] = waves
    return rows


def near(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(near(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(near(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=1e-8,rel_tol=1e-7)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    cfg=json.loads((HERE/'inputs.json').read_text(encoding='utf8'))
    rows=compute(cfg)
    dest=HERE/'results.json'
    if parser.parse_args().check:
        assert near(rows,json.loads(dest.read_text(encoding='utf8')))
        print('3419 fixed-source angular load and strain slopes verified.')
    else:
        dest.write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n',encoding='utf8')
