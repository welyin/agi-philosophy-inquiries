"""Finite angular-momentum work source, two coherent transfers, and observable limits."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def configuration(cfg, first, second):
    energies = list(cfg['initial_rest_energies'])
    for occupation, packet, dest in zip((first,second), cfg['quanta'], cfg['destinations']):
        energies[0] -= occupation * packet
        energies[dest] += occupation * packet
    assert min(energies) > 0
    return energies


def branch(cfg, j, first, second):
    sign = -1 if j < 0 else 1
    j = abs(j)
    r = cfg['radii']
    energies = configuration(cfg,first,second)
    low,high = 0.0,1.0/max(r)
    for _ in range(90):
        w = (low+high)/2
        angular = sum(e*x*x*w/math.sqrt(1-(x*w)**2) for x,e in zip(r,energies))
        if angular < j:
            low = w
        else:
            high = w
    w = (low+high)/2
    kinetic = 0.
    for x,e in zip(r,energies):
        gamma = 1/math.sqrt(1-(x*w)**2)
        kinetic += e*(gamma*x*w)**2/(gamma+1)
    return sign*w,kinetic


def evaluate(cfg, j):
    modes = [branch(cfg,j,*s) for s in ((0,0),(1,0),(0,1),(1,1))]
    w,kinetic = zip(*modes)
    return {'omega':w,'kinetic':kinetic,'one_transfer_energy_shift':kinetic[1]-kinetic[0],
            'omega_load_response':w[1]-w[0],
            'two_transfer_connected_energy':kinetic[3]-kinetic[2]-kinetic[1]+kinetic[0]}


def calculate(cfg):
    j = cfg['j_unit']*cfg['j_index']
    main = evaluate(cfg,j)
    reverse = evaluate(cfg,-j)
    assert reverse['kinetic'] == main['kinetic']
    assert all(a == -b for a,b in zip(reverse['omega'],main['omega']))
    assert main['omega_load_response'] < 0 < main['two_transfer_connected_energy']
    # With no rotation an on-axis-to-rim transfer exactly conserves energy.
    # Integrate the mechanical angular velocity response, without using the target clock phase.
    intervals = 64
    samples = [evaluate(cfg,j*i/intervals)['omega_load_response'] for i in range(intervals+1)]
    trapezoid = sum((a+b)/2 for a,b in zip(samples,samples[1:]))*j/intervals
    assert abs(trapezoid/main['one_transfer_energy_shift']-1) < 1e-10
    # An ideal pulse with zero delivered angular momentum can dress two transfers.
    # Extra phases from a distribution of J remain visible to reference partners.
    duration = math.pi*cfg['j_unit']/main['two_transfer_connected_energy']
    spread = [evaluate(cfg,i*cfg['j_unit'])['two_transfer_connected_energy']*duration/cfg['j_unit']
              for i in range(cfg['j_index']-cfg['j_halfwidth_indices'],
                             cfg['j_index']+cfg['j_halfwidth_indices']+1)]
    # One local phase per qubit calibrated at j0; no j-dependent controls are granted.
    errors = [0.0]*4
    for i in range(cfg['j_index']-cfg['j_halfwidth_indices'],
                   cfg['j_index']+cfg['j_halfwidth_indices']+1):
        energies = evaluate(cfg,i*cfg['j_unit'])['kinetic']
        for k in range(4):
            mismatch = (energies[k]-energies[0])-(main['kinetic'][k]-main['kinetic'][0])
            errors[k] = max(errors[k],abs(2*math.sin(.5*mismatch*duration/cfg['j_unit'])))
    assert .65 < max(errors) < .66
    # Opposite direction: transferring packet 2 inward negates the same rectangle.
    inward = main['kinetic'][1]-main['kinetic'][3]-main['kinetic'][0]+main['kinetic'][2]
    assert math.isclose(inward,-main['two_transfer_connected_energy'],rel_tol=1e-12)
    # Leading approximation for a specified macroscopic rotor; stable expressions
    # keep the angular and double-energy differences even in the extremely weak-load limit.
    f = cfg['physical_example']
    c,h,r,delta = f['c_m_s'],f['h_J_s'],f['radius_m'],f['energy_eV']*f['eV_J']
    inertia,omega = f['inertia_kg_m2'],2*math.pi*f['spin_Hz']
    delta_i = delta*(r/c)**2
    v = omega*r
    readings = {'per_load_delta_I_kg_m2':delta_i,'relative_inertia':delta_i/inertia,
                'single_clock_fractional_shift':-.5*(v/c)**2,
                'single_clock_Hz':-.5*(v/c)**2*delta/h,
                'spin_step_rad_s':-omega*delta_i/(inertia+delta_i),
                'two_identical_packets_conditional_Hz':omega**2*delta_i**2/(inertia*h),
                'one_percent_tangential_impact_tolerance_m':.01*omega*r*r/c}
    lab=cfg['empirical']
    central=lab['tower_z']-lab['rotor_k']
    bound=lab['zstat']+lab['zsys']+lab['kwidth']
    return {'nominal':main,'fixed_local_control_operator_error_by_state':errors,
            'clock_shift_from_angular_velocity_integral':trapezoid,
            'selected_total_J':j,'time_for_connected_phase_pi':duration,
            'connected_phase_range_rad':[min(spread),max(spread)],
            'max_operator_norm_error_connected_phase':max(abs(2*math.sin((p-math.pi)/2)) for p in spread),
            'centred_to_two_radii_sign_flip_energy':inward,'illustrative_iron_rotor':readings,
            'tower_minus_rotor_response_central':central,'tower_minus_rotor_one_width_box':[central-bound,central+bound]}


def verify(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            verify(a[key],b[key])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            verify(x,y)
    else:
        assert math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-280)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--check',action='store_true')
    g.add_argument('--write',action='store_true')
    args=p.parse_args()
    data=calculate(json.loads((HERE/'inputs.json').read_bytes()))
    target=HERE/'results.json'
    if args.write:
        with target.open('x',encoding='utf8',newline='\n') as f:
            f.write(json.dumps(data,indent=2,allow_nan=False)+'\n')
    else:
        verify(data,json.loads(target.read_bytes()))
        print('3045 conserved rotor clock shift, velocity integral and partner-sensitive phase verified.')
