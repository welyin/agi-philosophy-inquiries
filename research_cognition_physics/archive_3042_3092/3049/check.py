"""Finite strength and weak-limit source exchange through one quantized mediator."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def energy(x):
    return -x*x/(1+math.hypot(1,x))  # E_ground(x) minus E_ground(0)


def force(x):
    return -x*x/math.hypot(1,x)  # load derivative at the same separation, g'=-g/length


def contact(f,a,b):
    return f(a+b)-f(a)-f(b)+f(0)


def table(f,loads,scale):
    return np.array([[contact(f,scale*s,scale*t) for t in loads] for s in loads])


def determinant_box(table,halfwidth):
    vertices=[]
    for signs in itertools.product((-1,1),repeat=4):
        vertices.append(float(np.linalg.det(table+halfwidth*np.reshape(signs,(2,2)))))
    return [min(vertices),max(vertices)]


def ramp(cfg, strength, duration=400., steps=8000):
    # Propagate in the laboratory basis with the exact unitary at each midpoint.
    v = np.array([0.,1.],dtype=complex)
    integrated_ground_phase = 0.
    for i in range(2*steps):
        f = (i+.5)/steps if i<steps else (2*steps-i-.5)/steps
        x = f*strength
        h = math.hypot(1,x)
        dt = duration/steps
        a,b = v
        v = math.cos(h*dt)*v - 1j*(math.sin(h*dt)/h)*np.array([a+x*b,x*a-b])
        integrated_ground_phase += h*dt
    ideal = np.array([0.,np.exp(1j*integrated_ground_phase)])
    theta = abs(math.atan(strength))
    single = abs(strength)/(4*duration)*(2+theta/2)
    norm_bound = 2*single*math.hypot(1,theta/2)
    assert np.linalg.norm(v-ideal)<norm_bound and abs(np.vdot(v,v)-1)<1e-10
    return {'return_excited_probability':float(abs(v[0])**2),
            'distance_to_adiabatic_phase':float(np.linalg.norm(v-ideal)),
            'analytic_norm_bound':norm_bound}


def preparation_budget(a,b,hold):
    # Bound on the measured work/force at constant plateau after one rise.
    def bound(q):
        h = math.hypot(1,q)
        delta = abs(q)*(2+abs(math.atan(q))/2)/(4*400.)
        return np.array([2*h*delta**2,
                         2*q*q*delta**2/h + 2*abs(q)*delta/(h*h*hold)])
    return bound(a+b)+bound(a)+bound(b)+bound(0)


def compute(cfg):
    loads=cfg['load_strengths']
    original=table(energy,loads,1)
    outputs=[]
    for scale in cfg['load_reductions']:
        e=table(energy,loads,scale)
        f=table(force,loads,scale)
        outputs.append({'scale':scale,'energy':e.tolist(),'force':f.tolist(),
                        'energy_determinant':float(np.linalg.det(e)),
                        'normalized_determinant':float(np.linalg.det(e))/scale**6,
                        'largest_residual_from_finite_bilinear_model':
                            float(np.max(abs(e-scale**2*original)))})
    expected = -.75*(loads[0]*loads[1]*(loads[1]-loads[0]))**2
    assert abs(outputs[-1]['normalized_determinant']/expected-1) < .02
    half=table(energy,loads,.5)
    difference=half-original/4
    i,j=np.unravel_index(np.argmax(abs(difference)),(2,2))
    halfwidth=cfg['energy_readout_halfwidth']
    force_box=determinant_box(table(force,loads,1),cfg['force_readout_halfwidth'])
    energy_box=determinant_box(original,halfwidth)
    assert energy_box[1] < 0
    source,target=loads
    def transition_prob(x):
        return (x*x/(1+x*x))*math.sin(cfg['clock_hold_time']*math.hypot(1,x))**2
    coherent = {'single_gaps':[2*math.hypot(1,x) for x in loads],
                'same_sign_pair_gap':2*math.hypot(1,source+target),
                'flipped_pair_gap':2*math.hypot(1,source-target),
                'quench_excited_prob_same_sign':transition_prob(source+target),
                'quench_excited_prob_flipped':transition_prob(source-target)}
    prep = np.max([preparation_budget(a*scale,b*scale,cfg['average_force_hold_time'])
                   for scale in cfg['load_reductions'] for a in loads for b in loads],axis=0)
    remaining = np.array([cfg['energy_readout_halfwidth'],cfg['force_readout_halfwidth']])-prep
    assert np.min(remaining)>0
    # One two-level mediator can also accept two independent Hermitian directions.
    # At zero loading d²[-sqrt(1+x²+y²)] = -identity.
    complex_load_hessian = -np.eye(2)
    return {'plateau_preparation_error_energy_force':prep.tolist(),
            'remaining_instrument_width_energy_force':remaining.tolist(),
            'one_mediator_two_quadrature_hessian_determinant':float(np.linalg.det(complex_load_hessian)),
            'tables':outputs,'analytic_weak_determinant_coefficient':expected,
            'central_energy_determinant_box':energy_box,'central_force_determinant_box':force_box,
            'half_strength_holdout':{'loads':[loads[i],loads[j]],'predicted':float(half[i,j]),
                                     'fixed_bilinear_rival':float(original[i,j]/4),
                                     'minimum_mismatch_in_two_readout_boxes':float(abs(difference[i,j])-1.25*halfwidth)},
            'quench':coherent,'largest_load_ramp_8000':ramp(cfg,2*max(loads)),
            'largest_load_ramp_16000':ramp(cfg,2*max(loads),steps=16000)}


def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            check(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for i,j in zip(a,b):
            check(i,j)
    else:
        assert math.isclose(a,b,rel_tol=1e-7,abs_tol=3e-11)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--check',action='store_true')
    g.add_argument('--write',action='store_true')
    args=p.parse_args()
    data=compute(json.loads((HERE/'inputs.json').read_bytes()))
    target=HERE/'results.json'
    if args.write:
        with target.open('x',encoding='utf8',newline='\n') as f:
            f.write(json.dumps(data,indent=2,allow_nan=False)+'\n')
    else:
        check(data,json.loads(target.read_bytes()))
        print('3049 single mediator and finite sources, weak-limit coefficient and partner bound verified.')
