"""Reproduce the same-device noise prediction and the actual round-1938 return gates."""
import argparse
import hashlib
import json
import math
import runpy
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def spectra(data):
    sample, units = data['resonator'], data['constants']
    h, kb = units['planck_J_s'], units['boltzmann_J_K']
    levels = [h*nu*1e9/kb for nu in sample['frequencies_GHz']]
    vacuum = [2*h*nu*1e9*z*1e18 for nu,z in
              zip(sample['frequencies_GHz'], sample['loaded_ReZ_ohm'])]
    rows = []
    for t in sample['temperatures_K']:
        ratios = [math.exp(-e/t) for e in levels]
        absorb = [v/(1-r) for v,r in zip(vacuum,ratios)]
        emit = [s*r for s,r in zip(absorb,ratios)]
        for a,e,v in zip(absorb,emit,vacuum):
            assert math.isclose(a-e,v,rel_tol=1e-13)
        assert math.isclose(math.log(ratios[2])/math.log(ratios[0]), levels[2]/levels[0])
        rows.append({'T_K':t,'ratios_1_3':[ratios[0],ratios[2]],
                     'abs_1_3':[absorb[0],absorb[2]],'emit_1_3':[emit[0],emit[2]]})
    reported, width = sample['high_line_abs_report_nV2_Hz']
    interval = [reported-width, reported+width]
    assert all(interval[0] <= row['abs_1_3'][1] <= interval[1] for row in rows)
    return {'hnu_over_kB_K':levels, 'baseline_nV2_per_Hz':vacuum,
            'table_nV2_per_Hz':rows,'reported_high_interval':interval,
            'prediction_minus_report_over_quoted_width_cold':(vacuum[2]-reported)/width,
            'max_classical_two_sided_high_at_max_T':
                2*kb*max(sample['temperatures_K'])*sample['loaded_ReZ_ohm'][2]*1e18}


def photocounts(data, levels):
    spec = data['counterexample']
    r,s = [math.exp(-levels[i]/spec['working_T_K']) for i in [0,2]]
    a,b = spec['efficiencies']
    terms = spec['terms']
    lower = upper = transfer = 0.
    for k in range(1,terms+1):
        for l in range(1,terms+1):
            weight = a*(1-a)**(k-1)*b*(1-b)**(l-1)
            lower += weight * max(0., r**k+s**l-1)
            upper += weight * min(r**k,s**l)
            transfer += weight*r**k*s**l
    p1,p3 = a*r/(1-(1-a)*r),b*s/(1-(1-b)*s)
    assert r+s < 1 and lower==0
    assert lower < p1*p3 < upper
    assert abs(transfer-p1*p3) < 1e-14
    return {'marginal_click_probabilities':[p1,p3],
            'sharp_joint_min':lower,'sharp_joint_max_truncated':upper,
            'max_tail_absolute_bound':r**(terms+1)+s**(terms+1),
            'product_joint':p1*p3,
            'independent_trials_for_at_least_one_with_prob_0.95':
                math.ceil(math.log(.05)/math.log1p(-p1*p3))}


def inherited(data):
    source = data['original']
    old = runpy.run_path(str(HERE/source['birth']))
    routed = runpy.run_path(str(HERE/source['routed_gate']))
    prepared = load(HERE/source['preparation'])
    frozen = load(HERE/source['frozen_result'])['1935_source_populations']
    amp = old['old_transfer']()
    s = abs(amp[0,0])**2
    pa, pb = [prepared['probability_excited_'+m] for m in ('A','B')]
    u,_ = routed['routed_operation'](math.pi/3,math.pi/4,old)
    ident = np.eye(2)
    xp, yp = (ident+old['Z'])/2,(ident+old['Y'])/2
    ym, xm = ident-yp,ident-xp
    z_to_y = np.kron(xp.T,yp)
    y_to_y = np.kron(yp.T,yp)
    meters = [np.kron(xp.T,ym),np.kron(xm.T,yp)]
    def count(m,j):
        return float(np.trace(m@j).real)
    basis = []
    for initial in [(0,0),(0,1),(1,0),(1,1)]:
        def evolve(way, start, end):
            v = u.conj().T if way else u
            maps = routed['blocks'](v,initial,amp,way,start,end)
            return {k:old['transposed_swap'](j) if way else j for k,j in maps.items()}
        release,reverse = evolve(False,0,0),evolve(True,0,0)
        training,undo = evolve(False,0,1),evolve(True,1,0)
        tagged = release.get((1,-1),np.zeros((4,4)))
        basis.append([count(z_to_y,sum(release.values())),count(z_to_y,sum(reverse.values())),
                      *[count(m,j) for m in meters for j in [sum(training.values()),sum(undo.values())]],
                      count(y_to_y,sum(release.values())),count(z_to_y,tagged)])
    basis = np.array(basis)
    slopes = basis[0]-basis[1]-basis[2]+basis[3]
    np.testing.assert_allclose(slopes[:6],0,atol=1e-13)
    np.testing.assert_allclose(basis[:,6]/s,[1,.5,21/32,9/32],atol=1e-12)
    np.testing.assert_allclose(slopes[6:]/s,[1/8,-3/16],atol=1e-12)
    rows = []
    for joint in [max(0.,pa+pb-1),pa*pb,min(pa,pb)]:
        weights = [1-pa-pb+joint,pb-joint,pa-joint,joint]
        numbers = weights@basis
        estimate = 8*(numbers[6]/s-1+11*pa/32+pb/2)
        np.testing.assert_allclose(estimate,joint,atol=1e-13)
        np.testing.assert_allclose(numbers[7],s*(3/16)*(pa-joint),atol=1e-13)
        rows.append({'p11':joint,'six_original_coarse':numbers[:6].tolist(),
                     'additional_Y_Y':numbers[6],'actual_heat':numbers[7]})
    np.testing.assert_allclose(rows[1]['actual_heat'],frozen['actual_A_to_B_and_polarization_per_attempt'],atol=1e-11)
    return {'front_success':s,'joint_examples':rows,'YY_conditionals_over_s':(basis[:,6]/s).tolist(),
            'd_heat_d_YY_fixed_populations_and_front':slopes[7]/slopes[6]}


def tidy(obj):
    if isinstance(obj, dict):
        return {k:tidy(v) for k,v in obj.items()}
    if isinstance(obj, list):
        return [tidy(v) for v in obj]
    if isinstance(obj,(float,np.floating)):
        return float(format(obj,'.11g'))
    return obj


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    inputs = load(HERE/'inputs.json')
    response = spectra(inputs)
    out = tidy({'chip':response,'proposed_joint':photocounts(inputs,response['hnu_over_kB_K']),
                'ancestor':inherited(inputs)})
    serial = json.dumps(out,ensure_ascii=False,indent=2)+'\n'
    path = HERE/'results.json'
    if args.check:
        if load(path)!=out:
            raise SystemExit('Frozen output mismatch')
    else:
        path.write_text(serial,encoding='utf-8')
    print(hashlib.sha256(serial.encode()).hexdigest()[:12])
