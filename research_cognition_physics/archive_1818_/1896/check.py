"""A common scattering work source for an entire number-changing converter."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
I2 = np.eye(2)
X = np.array([[0.,1.],[1.,0.]])


def read(path):
    return json.loads(path.read_bytes())


def adjoint(a):
    return a.conj().T


def exp_series(a):
    term = np.eye(a.shape[0])
    result = term.copy()
    for n in range(1,64):
        term = term @ a / n
        result += term
        if np.linalg.norm(term)<1e-17:
            return result
    raise ArithmeticError("transfer exponential did not converge")


def amplitudes(k, outgoing, strength):
    coupling = strength*X/math.sqrt(k*outgoing)
    even = np.linalg.solve(I2+1j*coupling,I2-1j*coupling)
    reflected, transmitted = (even-I2)/2,(even+I2)/2
    return np.block([[transmitted,reflected],[reflected,transmitted]])


def finite_slab(k, energy_difference, strength, width):
    outgoing = math.sqrt(k*k-energy_difference)
    values = np.array([k,outgoing])
    upper = width*I2
    lower = 2*strength*X - width*np.diag(values**2)
    step = exp_series(np.block([[0*I2,upper],[lower,0*I2]]))
    fwd = np.diag(1/np.sqrt(values))
    slopes = 1j*np.diag(np.sqrt(values))
    port = np.block([[fwd,fwd],[slopes,-slopes]])
    transfer = np.linalg.solve(port,step@port)
    t11,t12,t21,t22 = transfer[:2,:2],transfer[:2,2:],transfer[2:,:2],transfer[2:,2:]
    rr, tr = -np.linalg.solve(t22,t21), np.linalg.inv(t22)
    return np.block([[t11+t12@rr,t12@tr],[rr,tr]])


def weights(word, sources):
    return [sum(w*math.prod(r[1,s,s].real for s in word) for r,w in mixture)
            for mixture in [[(sources.mean(axis=0),1.)], [(s,.5) for s in sources]]]


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):
        return [rounded(v) for v in x]
    if isinstance(x,(float,np.floating)):
        return 0. if abs(x)<1e-11 else float(f'{x:.10g}')
    return x


def run():
    cfg = read(HERE/'inputs.json')
    heights = read(HERE/cfg['two_heights'])
    old = runpy.run_path(str(HERE/cfg['converter']))
    independent = read(HERE/cfg['training_source'])
    catalogue, sources = old['catalogue'](),old['physical_inputs']()
    words = cfg['registered_words']
    costs = cfg['costs_in_old_work_steps_by_source_K_D_anti_flag']
    E0 = cfg['lower_equivalent_incident_relative_kinetic_energy_in_steps']
    strength = cfg['dimensionless_reference_contact']
    width = cfg['dimensionless_square_contact_width']
    bandwidth = cfg['relative_wave_number_support_half_width']
    cap = cfg['independent_absolute_detuning_prequalification_in_steps']
    h, lapse = heights['common_work_quantum'],heights['K']
    all_residuals, rows = [],{}
    max_slab_error = 0.
    for word,(species,mode,receipt) in sorted(catalogue.items()):
        key = ''.join(map(str,word))
        heavy = int(species=='Dirac')
        features = [-int(j==s) for j in word for s in (1,2)]
        features += [2*sum(mode) if species=='KG' else 0,heavy,heavy,receipt]
        r = sum(x*y for x,y in zip(features,costs))
        all_residuals.append(r)
        if key not in words:
            continue
        weight, shared = weights(word,sources)
        assert abs(r-independent['selected_words'][key]['residual_in_work_quanta'])<1e-12
        alternatives = [r] if key!='222' else [r,r+1]
        per_setting=[]
        for actual in alternatives:
            k = 1.
            s = math.sqrt(1-actual/E0)
            exact = amplitudes(k,s,strength)
            approx = finite_slab(k,actual/E0,strength,width)
            assert np.linalg.norm(adjoint(approx)@approx-np.eye(4))<1e-12
            assert np.linalg.norm(amplitudes(k,s,-strength)@exact-np.eye(4))<1e-12
            loss = np.linalg.norm(approx-exact,ord=2)
            max_slab_error = max(max_slab_error,loss)
            running = np.array([1.,0,0,0])
            even = np.array([1.,0,1.,0])/math.sqrt(2)
            odd = np.array([1.,0,-1.,0])/math.sqrt(2)
            even_reverse = np.array([0.,1.,0.,1.])/math.sqrt(2)
            prob = lambda inp, labels: float(sum(abs((exact@inp)[j])**2 for j in labels))
            single, two, forbidden = [prob(inp,[1,3]) for inp in (running,even,odd)]
            assert abs(two-2*single)<1e-12 and forbidden<1e-25
            assert abs(two-prob(even_reverse,[0,2]))<1e-12
            assert abs(E0*(k*k-s*s)-actual)<1e-12
            per_setting.append({'work_steps':actual,'outgoing_wave_number_ratio':s,
                        'one_sided_conversion':single,'even_conversion_each_way':two,
                        'odd_conversion':forbidden,'one_sided_and_source_per_original':single*weight})
        rows[key]={'source_weight_independent_and_shared':[weight,shared],'settings':per_setting}
    assert min(all_residuals)>=-cap and max(all_residuals)<=cap
    km, kM = 1-bandwidth,1+bandwidth
    sm, sM = math.sqrt(km**2-cap/E0),math.sqrt(kM**2+cap/E0)
    ratios = [strength**2/(kM*sM),strength**2/(km*sm)]
    lower = min(2*x/(1+x)**2 for x in ratios)
    # Rigorous transfer-matrix and finite-packet budgets in proof sections 3 and 4.
    vmax = cfg['dimensionless_max_contact_strength']
    zmax = max(kM**2,sM**2,1.)
    change = width*zmax*math.exp(2*vmax+width*zmax)
    port_condition = max(kM,sM,1/km,1/sm)
    eta = port_condition*change
    transfer_norm = port_condition*(1+2*vmax)+eta
    # End-face amplitudes and centre-referenced free amplitudes differ by
    # diagonal propagation phases on both sides of the finite layer.
    slab_error = math.sqrt(2*(1+(1+transfer_norm)**2))*eta + 3*max(kM,sM)*width
    assert max_slab_error < slab_error
    T = cfg['dimensionless_preparation_and_readout_time_each']
    C = 2/math.sqrt(bandwidth)+5*math.sqrt(2*bandwidth)
    tail = C/math.sqrt(2*math.pi*1.7*T)
    # 24 tails include early/late and finite apertures, 12 sector-amplitude differences
    # and the two appearances of the actual interaction interval.
    inside = 40*math.sqrt(2*bandwidth*width/(2*math.pi))
    packet_error = 24*tail+12*slab_error+2*inside
    assert packet_error<.002
    ceiling = .5+cfg['pool_upper_accidental_or_odd_correction']
    average = cfg['independent_pool_lower_bound']
    min_port = len(words)*average-(len(words)-1)*ceiling
    min_source = min(v['source_weight_independent_and_shared'][0] for v in rows.values())
    line_floor = min_source*(min_port-cfg['extra_false_or_lost_named_line_given_accepted_word'])
    false_cap = cfg['per_original_false_line_probability_cap']
    assert line_floor > false_cap and lower-packet_error>average
    # For rare slots, compare the number X of line hits to N times the midpoint.
    threshold = (line_floor+false_cap)/2
    def kl(t,p):
        return t*math.log(t/p)+(1-t)*math.log((1-t)/(1-p))
    exposure = math.ceil(math.log(200)/min(kl(threshold,line_floor),kl(threshold,false_cap)))
    pool_exposure = math.ceil(math.log(200)/(2*.004**2))
    # No port need be assumed for this converse: turn off only the held-out edge.
    assert 6*ceiling/7 < average
    return rounded({'all_26_nonvacuum_work_range_steps':[min(all_residuals),max(all_residuals)],
        'per_word':rows,'input_bank_work_per_upper_flight':E0*h/lapse,
        'prequalified_outgoing_wave_numbers':[sm,sM], 'one_sided_point_lower':lower,
        'slab_amplitude_bound_and_sample_max':[slab_error,max_slab_error],
        'finite_packet_total_norm_error':packet_error,
        'one_sided_nominal_finite_floor':lower-packet_error,
        'dimensionless_readout_time_each':T,'upper_local_time_each_in_hbar_per_EKG':T*lapse/(E0*h),
        'aperture_half_length_in_inverse_incident_wave_number':4*T,
        'equal_weight_pool_true_mean_lower_assumed':average,'one_sided_upper_with_budget':ceiling,
        'inferred_lowest_of_seven_named_ports':min_port,
        'pooled_stratification_offers_per_original':len(words)*min_source,
        'independently_qualified_pooled_trials_for_0p004_margin_at_99p5_percent':pool_exposure,
        'expected_original_offers_for_that_many_qualified_pooled_trials':pool_exposure/(len(words)*min_source),
        'true_and_false_window_bounds_per_original':[line_floor,false_cap],
        'test_threshold_per_original':threshold,'raw_exposure_error_each_side_below_half_percent':exposure,
        'six_work_meter_total_error_in_steps':6*cfg['full_work_estimation_error_in_steps'],
        'model_one_clock_corrected_upper_holdout_shift':h/lapse,
        'inherited_pair_offset_in_work_steps':independent['pair_excess_in_work_quanta']})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    verify=parser.parse_args().check
    result=run()
    body=json.dumps(result,indent=2)+'\n'
    dest=HERE/'results.json'
    if verify:
        assert json.loads(dest.read_bytes())==result
    else:
        dest.write_text(body,encoding='utf-8')
    print('1896',hashlib.sha256(body.encode()).hexdigest()[:12])
