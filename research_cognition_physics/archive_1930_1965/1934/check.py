"""Exact finite RF ladder and number-preserving optical modes of round 1934."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def converter(n, m, cap, angle):
    """Work in the actual joint energy sector; trim unavailable RF positions."""
    js = np.array([j for j in range(n+1) if 0 <= m-j <= cap])
    ham = np.zeros((len(js), len(js)))
    for i, j in enumerate(js[:-1]):
        ham[i+1,i] = ham[i,i+1] = math.sqrt((n-j)*(j+1))
    values, vectors = np.linalg.eigh(ham)
    return js, (vectors * np.exp(-1j*angle*values)) @ vectors.conj().T


def accepted(n, m, cap, x, tap, gt, ratio, phi, when, offset):
    # offset=0: upper ion, low absorption. offset=1: lower ion, high absorption.
    js, rotation = converter(n,m+offset,cap,math.acos(math.sqrt(x)))
    source = rotation[:,0]
    success = np.zeros(n, dtype=complex)
    for j, amplitude in zip(js, source):
        count = j if offset else n-j
        if not count:
            continue
        balance = m+offset-j
        phase = np.exp(-1j*phi*(m+offset if when=='before' else
                               balance if when=='after' else 0))
        tap_amplitude = math.sqrt(count*tap*(1-tap)**(n-1))
        # Both missing oscillator phases are common or calibrated.
        success[j-offset] = amplitude * phase * tap_amplitude * math.sin(gt*ratio[offset])
    return success


def measured(n,m,cap,x,tap,gt,ratio,phi,when):
    arms = [accepted(n,m,cap,x,tap,gt,ratio,phi,when,k) for k in (0,1)]
    norms = [float(np.vdot(v,v).real) for v in arms]
    # The i compensates the high-mode amplitude -i from the calibrated converter.
    fringe = 1j*np.vdot(*arms) / math.sqrt(norms[0]*norms[1])
    _, back = converter(n-1,m,cap,-math.acos(math.sqrt(x)))
    echo = [float(abs((back@v)[0])**2/p) for v,p in zip(arms,norms)]
    return {'success_upper_lower':norms, 'corrected_XY_for_balanced_input':
            [float(fringe.real),float(fringe.imag)], 'all_remaining_low_RF_restored':echo,
            'conditional_Bell_fidelity_to_unperturbed_code':
            float(.5 + (1j*np.vdot(*arms)).real/sum(norms))}


def clean(obj):
    if isinstance(obj,dict):
        return {k:clean(v) for k,v in obj.items()}
    if isinstance(obj,(tuple,list)):
        return [clean(v) for v in obj]
    if isinstance(obj,float):
        return 0.0 if abs(obj)<5e-11 else round(obj,10)
    return obj


def check_writing_and_separate_banks(n,m,cap,x,q,gt,ratio):
    # The two write substeps retain an arbitrary label on a remote partner.
    after_write = []
    for ancestor in (0,1):
        upper = 1
        balance = m
        if ancestor:
            upper, balance = 0, m+1
        restored = ancestor ^ (upper==0)
        assert restored==0 and upper+balance==1+m
        after_write.append((restored, upper, balance))
    # When a different bank drives the converter, both conversions start at m.
    # Keep BOTH physical balances and every remaining color occupation.
    js, unitary=converter(n,m,cap,math.acos(math.sqrt(x)))
    states=[]
    for offset in (0,1):
        vector={}
        for j,coefficient in zip(js,unitary[:,0]):
            count=j if offset else n-j
            if count:
                key=(j-offset,m+offset,m-j)
                amp=coefficient*math.sqrt(count*q*(1-q)**(n-1))*math.sin(gt*ratio[offset])
                vector[key]=amp
        states.append(vector)
    overlap=sum(np.conjugate(value)*states[1].get(key,0) for key,value in states[0].items())
    norms=[sum(abs(v)**2 for v in state.values()) for state in states]
    assert abs(overlap)==0 and abs(norms[0]-norms[1])<2e-14
    return {'write_endpoints_blank_upflag_balance':after_write,
            'conditional_polarization_visibility':float(abs(overlap)/math.sqrt(np.prod(norms))),
            'conditional_Bell_fidelity':float(.5+abs(overlap)/sum(norms)),
            'success_per_initial_attempt':float(norms[0])}


def run():
    a=json.loads((ROOT/'inputs.json').read_text(encoding='utf8'))
    n,m,cap = a['N'],a['rf_initial'],a['rf_capacity']
    assert m>=n and cap>=m+1
    ratio=a['raman_g_low_high']
    assert ratio==[1,2] and a['energy_rf_step']==1
    e0,e1=a['pump_low_high']
    el,eu,ed=a['ion_lower_upper_final']
    out=a['output_degenerate_polarizations']
    assert e1-e0==eu-el==1 and eu+e0==el+e1==ed+out
    initial=eu+n*e0+m
    for k in (0,1):
        for j in range(n+1):
            assert (eu if k==0 else el)+(n-j)*e0+j*e1+m+k-j==initial
    assert ed+out+(n-1)*e0+m==initial
    y=(math.sqrt(5)-1)/4  # cos^2(g_low t_Raman)
    gt=math.acos(math.sqrt(y))
    x=4*y/(1+4*y)         # low mode probability after frequency rotation
    q=1/n
    single=n*q*(1-q)**(n-1)
    conditional=(3-math.sqrt(5))/2
    phi=a['phase_intervention_rad']
    all_rows={k:measured(n,m,cap,x,q,gt,ratio,phi,k)
              for k in ['none','before','after']}
    predicted_echo=abs(x+(1-x)*np.exp(1j*phi))**(2*(n-1))
    for row in all_rows.values():
        assert max(abs(v-single*conditional) for v in row['success_upper_lower'])<2e-14
    for key, expected in [('none',1),('before',1),('after',predicted_echo)]:
        assert max(abs(v-expected) for v in all_rows[key]['all_remaining_low_RF_restored'])<2e-13
    assert np.allclose(all_rows['before']['corrected_XY_for_balanced_input'],
                       [math.cos(phi),-math.sin(phi)],atol=1e-12)
    assert np.allclose(all_rows['after']['corrected_XY_for_balanced_input'],[1,0],atol=1e-12)
    split=check_writing_and_separate_banks(n,m,cap,x,q,gt,ratio)
    assert abs(split['success_per_initial_attempt']-single*conditional)<2e-14
    # Verify explicit positive-time implementation of inverse, incl. Fock signs.
    angle=math.acos(math.sqrt(x))
    for total in (n-1,n):
        _,u=converter(total,m,cap,angle)
        _,v=converter(total,m,cap,2*math.pi-angle)
        assert np.max(abs(v@u-np.eye(total+1)))<2e-13
    return clean({'round':1934,'calibration':{'clock_gLow_tRaman':gt,
            'low_share':x,'converter_g_t':angle,'per_photon_tap_probability':q,
            'tap_beamsplitter_g_t':math.asin(math.sqrt(q)),
            'inverse_converter_positive_g_t':2*math.pi-angle},
            'total_energy_each_path':initial,'RF_original_restored_after_plain_success':m,
            'low_photons_left_after_plain_success':n-1,'one_tapped_probability':single,
            'best_balanced_given_one_tap_for_ratio_1_to_2':conditional,
            'success_per_initial_attempt':single*conditional,
            'ordinary_light_pump_local_first_order_visibility':0,
            'shared_RF':all_rows,'independently_written_RF_without_merging':split})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    payload=(json.dumps(run(),indent=2,sort_keys=True)+'\n').encode()
    target=ROOT/'results.json'
    if parser.parse_args().check:
        if target.read_bytes()!=payload:
            raise SystemExit('archived results differ')
    else:
        target.write_bytes(payload)
    print(hashlib.sha256(payload).hexdigest()[:12])
