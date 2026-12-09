"""A two-port quantum exchange drives both the spatial and the on-site bonds."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('straight_path', HERE.parent/'3413'/'check.py')
straight = importlib.util.module_from_spec(spec)
spec.loader.exec_module(straight)
MASS_MULTIPLIERS = [(math.sqrt(5)+1)/2, (math.sqrt(5)-1)/2]


def sum_axes(value):
    return value[:, None, None] + value[None, :, None] + value[None, None, :]


def matter(angle, ratio, grid, temps):
    co, si = math.cos(angle), math.sin(angle)
    f = 2*(co*np.sin(grid)-si*np.sin(3*grid))
    g = 2*(-si*np.sin(grid)-co*np.sin(3*grid))
    v = 2*(co*np.cos(grid)-3*si*np.cos(3*grid))
    xx = f[:, None, None]**2
    yy = f[None, :, None]**2
    vx = v[:, None, None]**2
    vy = v[None, :, None]**2
    kinetic, mixed, second = map(sum_axes, (f*f, f*g, g*g))
    thermal = np.zeros(len(temps))
    mass_bond_load = energy = torque = stiffness = electric = magnetic = 0.
    masses = []
    for u in MASS_MULTIPLIERS:
        m = ratio*(co+si)*u
        dm = ratio*(co-si)*u
        masses.append(m)
        w = kinetic + m*m
        e = np.sqrt(w)
        eprime = (mixed + m*dm)/e
        torque += np.mean(eprime)
        energy -= np.mean(e)
        stiffness += np.mean((w + eprime**2 - second - dm**2)/e)
        mass_bond_load += np.mean(m*u*(co+si)/e)
        electric += np.mean(vy*(1-yy/w)/(4*w*e))
        magnetic += np.mean(vx*vy*(1-5*xx*yy/w**2)/(4*w*e))
        for i, t in enumerate(temps):
            thermal[i] += np.mean(eprime*(np.tanh(e/(2*t)) if t else 1))
    light_cone = 4*(co-3*si)**2
    return {'angle': angle, 'internal_ratio': ratio, 'masses': masses,
            'ground_energy_per_site': energy, 'torque_per_site': torque,
            'stiffness_per_site': stiffness, 'internal_ratio_force_per_site': mass_bond_load,
            'squared_matter_speed': light_cone, 'electric': electric, 'magnetic': magnetic,
            'squared_response_speed': magnetic/electric, 'cone_residual': magnetic-light_cone*electric,
            'thermal_torques_per_site': dict(zip(map(str, temps), thermal))}


def residual(point, grid):
    values = matter(*point, grid, [])
    return np.array([values['torque_per_site'], values['cone_residual']])


def equilibrium(angle, d, grid):
    for _ in range(9):
        obs = matter(angle, d, grid, [])
        correction = obs['torque_per_site']/obs['stiffness_per_site']
        angle += correction
        if abs(correction) < 1e-12:
            return matter(angle, d, grid, [])
    raise ArithmeticError('rotation equilibrium did not converge')


def compute(cfg):
    assert cfg['spatial_amplitude'] == 1
    rows = []
    for size in cfg['meshes']:
        grid = np.pi*((np.arange(size)+0.5)/size-0.5)
        point = np.array([cfg['theta_start'], cfg['internal_ratio_start']])
        for _ in range(8):
            values = residual(point, grid)
            if np.linalg.norm(values) < 1e-12:
                break
            steps = 2e-5*np.eye(2)
            jac = np.column_stack([(residual(point+h, grid)-residual(point-h, grid))/(4e-5)
                                   for h in steps])
            point -= np.linalg.solve(jac, values)
        theta, d = point
        obs = matter(theta, d, grid, cfg['temperature_holdout'])
        assert max(abs(obs[key]) for key in ['torque_per_site','cone_residual']) < 1e-12
        assert obs['stiffness_per_site'] > 1 and obs['electric'] > 0 and obs['magnetic'] > 0
        result = {'grid': size, 'root': obs}
        if size == cfg['meshes'][-1]:
            clock = math.sqrt(obs['stiffness_per_site']/cfg['mechanical_inertia_per_site'])
            h = cfg['recoil_window']
            load = [matter(theta+v*h, d, grid, []) for v in [-1, 1]]
            diff = (load[0]['torque_per_site'] - load[1]['torque_per_site'])/(2*h)
            assert abs(diff-obs['stiffness_per_site']) < 3e-5
            result['slow_small_oscillation_frequency'] = clock
            result['clamped_torques_at_minus_plus_offset'] = [o['torque_per_site'] for o in load]
            control = []
            for sign in [-1, 1]:
                eq = equilibrium(theta, d*(1+sign*cfg['ratio_fraction_control']), grid)
                control.append({'internal_ratio': eq['internal_ratio'], 'angle': eq['angle'],
                                'relative_squared_speed_mismatch':
                                eq['squared_response_speed']/eq['squared_matter_speed']-1})
            result['off_design_equilibria'] = control
            r, j = -math.tan(theta), math.cos(theta)
            bands = straight.response(r, j, obs['masses'], grid)
            assert abs(obs['electric'] - bands['electric']) < 2e-13
            result['finite_wave'] = [straight.finite_wave(r, j, obs['masses'], grid,
                                          bands['channels_heavy_light'], q) for q in cfg['wavevectors']]
        rows.append(result)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    cfg = json.loads((HERE/'inputs.json').read_text(encoding='utf8'))
    result = compute(cfg)
    path = HERE/'results.json'
    if parser.parse_args().check:
        assert straight.near(result, json.loads(path.read_text(encoding='utf8')))
        print('3417 same filled sea, stable rotor, transverse response and controls passed.')
    else:
        path.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf8')
