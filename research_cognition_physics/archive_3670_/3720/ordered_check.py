"""Thermal Fock enumeration of two ordered, colour-resolved Raman jumps.

Only input occupations are truncated. Raised states at the top are retained.
A fresh bath mode at each tested delay represents the thermal attenuator's port.
No four-point Gaussian factorization is used to obtain any polynomial coefficients.
"""
import argparse
import cmath
import itertools
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def jump(state, weights, create):
    final = {}
    for numbers, amp in state.items():
        for mode, weight in enumerate(weights):
            n = numbers[mode]
            if weight == 0 or (n == 0 and not create):
                continue
            new = list(numbers)
            new[mode] += 1 if create else -1
            key = tuple(new)
            element = weight.conjugate()*math.sqrt(n+1) if create else weight*math.sqrt(n)
            final[key] = final.get(key, 0) + element*amp
    return final


def norm(state):
    return math.fsum(z.real*z.real + z.imag*z.imag for z in state.values())


def overlap(left, right):
    return sum(a.conjugate()*right.get(k, 0) for k,a in left.items())


def fock(couplings, phase, nu, cutoff):
    """Second jump through the undamped modes or the thermal reservoir, separately."""
    ratio = nu/(1+nu)
    weights = [(1-ratio)*ratio**n for n in range(cutoff)]
    propagated = [couplings[0]*cmath.exp(-.5j*phase),couplings[1]*cmath.exp(.5j*phase)]
    output = dict.fromkeys(('RB_system','BR_system','RB_bath','BR_bath','red_real','red_imag','blue_real','blue_imag'),0.0)
    for n,m in itertools.product(range(cutoff), repeat=2):
        prob = weights[n]*weights[m]
        ket = {(n,m): 1.0}
        red, blue = (jump(ket,couplings,up) for up in (True, False))
        output['RB_system'] += prob*norm(jump(red,propagated,False))
        output['BR_system'] += prob*norm(jump(blue,propagated,True))
        # The pieces with and without a bath jump have different final bath numbers.
        # Sum its occupation exactly: blue has mean norm^2 nu, red nu+1.
        output['RB_bath'] += prob*norm(red)*nu
        output['BR_bath'] += prob*norm(blue)*(nu+1)
        for colour,first,create in (('red',red,True),('blue',blue,False)):
            first_order = overlap(jump(ket,propagated,create),first)
            output[colour+'_real'] += prob*first_order.real
            output[colour+'_imag'] += prob*first_order.imag
    return output


def coefficients(nu,cutoff):
    amplitudes = ([1,0],[0,1],[1/math.sqrt(2),1/math.sqrt(2)])
    models = {'selected_once': [], 'coherent_pair': []}
    first_order_errors = []
    for phase in (0.0, math.pi, math.pi/2):
        left,right,together = [fock(c,phase,nu,cutoff) for c in amplitudes]
        mix = {k:(v+right[k])/2 for k,v in left.items()}
        for colour in ('red','blue'):
            first_order_errors.append(math.hypot(mix[colour+'_real']-together[colour+'_real'],
                                                 mix[colour+'_imag']-together[colour+'_imag']))
        models['selected_once'].append(mix)
        models['coherent_pair'].append(together)
    fits = {}
    for name,samples in models.items():
        fits[name] = {}
        for order in ('RB','BR'):
            sys = [s[order+'_system']/(nu*(nu+1)) for s in samples]
            bath = samples[0][order+'_bath']/(nu*(nu+1))
            c0,c1 = (sys[0]+sys[1])/2,(sys[0]-sys[1])/2
            # Only 0 and ±1 relative-frequency harmonics occur after two linear jumps.
            fits[name][order] = [bath,c0-bath,c1,sys[2]-c0]
    return fits,max(first_order_errors)


def gate_moment(rate,delay,gate):
    # Independent uniform time tags in equal rectangular gates centred at 0 and delay.
    # Exact positive-delay average, not a replacement for a measured optical filter.
    x = rate*gate/2
    correction = (cmath.sinh(x)/x)**2 if x else 1
    return cmath.exp(rate*delay)*correction


def observed(fit,linewidth,split,delay,gate):
    damp = -2*math.pi*linewidth
    survival = gate_moment(damp,delay,gate).real
    beat = gate_moment(damp+2j*math.pi*split,delay,gate)
    g = {}
    for order,(bath,offset,cosine,sine) in fit.items():
        g[order] = bath+offset*survival+cosine*beat.real+sine*beat.imag
    d0 = sum(fit['RB'][:3])-sum(fit['BR'][:3])
    g['relative_order_contrast'] = (g['RB']-g['BR'])/d0
    return g


def calculate():
    d = json.loads((HERE/'inputs.json').read_text(encoding='utf-8-sig'))
    spec = d['design']
    nu, split = spec['occupancy_for_ordered_counts'],spec['frequency_splitting_Hz']
    width = d['values']['native_linewidth_Hz']
    tau = 1/(2*split)
    cutoff = 26
    fits,first_error = coefficients(nu,cutoff)
    # A two-jump squared norm is bounded by (n+m+2)^2 for the registered nu=.5.
    # For geometrically distributed n,m, the union bound and memorylessness at n>=L
    # give this rigorous tail for the unnormalized omitted probabilities.
    r = nu/(1+nu)
    raw_tail = 2*r**cutoff*((cutoff+2+2*nu)**2+2*nu*(nu+1))
    assert 0 < nu <= 1 and raw_tail/(nu*(nu+1)) < 1e-8
    assert first_error < 1e-12
    examples = {}
    for name,fit in fits.items():
        examples[name] = {label:observed(fit,width,split,delay,gate) for label,delay,gate in
            (('ideal_zero_plus',0,0),('quarter_beat',tau/2,0),('half_beat',tau,0),
             ('half_beat_two_4us_gates',tau,4e-6),('half_beat_eight_lifetimes_after',tau+8/(2*math.pi*width),0))}
    assert abs(examples['coherent_pair']['ideal_zero_plus']['RB']-4)<1e-8
    assert abs(examples['selected_once']['ideal_zero_plus']['BR']-4/3)<1e-8
    assert abs(examples['coherent_pair']['half_beat']['relative_order_contrast'])<1e-8

    # Independent conservative certificate: sine is 1-Lipschitz at the beat node.
    jitter = spec['delay_jitter_s']
    lo,hi = spec['homogeneous_linewidth_Hz']
    frequency_margin = spec['fractional_split_error']
    phase_error = max(abs(math.pi*(split*(1+f)*(tau+t)-.5)) for f,t in
                      itertools.product((-frequency_margin,frequency_margin),(-jitter,jitter)))
    select_lower = math.exp(-2*math.pi*hi*(tau+jitter))
    coherent_upper = math.exp(-2*math.pi*lo*(tau-jitter))*phase_error**2
    return {'full_input_thermal_truncation': {'cutoff_exclusive_per_original_mode':cutoff,
              'raw_two_jump_tail_upper':raw_tail,'each_normalized_g_absolute_tail_upper':raw_tail/(nu*(nu+1)),
              'thermal_weights':'unnormalized product of classical geometric probabilities; all transition ket outputs retained'},
            'relative_phase_Fock_coefficients_bath_dampedConstant_dampedCos_dampedSin':fits,
            'tested_first_order_complex_correlator_discrepancy':first_error,
            'ordered_rates_and_finite_gate_examples':examples,
            'independent_lipschitz_certificate':{'one_frequency_lower':select_lower,'coherent_upper':coherent_upper,
              'gap_with_two_readout_margins':select_lower-coherent_upper-2*spec['ratio_readout_halfwidth']},
            'scope':'The 4 us gate is a time-tag illustration; width plus 1 us centre offset fits the 5 us effective-delay budget. Optical colour selection, absence of within-colour path information, detector response and stable thermal preparation require separate calibration. No new measured events.'}


def compare(new, old):
    if isinstance(new,dict):
        assert new.keys()==old.keys()
        for k in new: compare(new[k],old[k])
    elif isinstance(new,list):
        assert len(new)==len(old)
        for a,b in zip(new,old): compare(a,b)
    elif isinstance(new,(float,int)):
        assert math.isclose(new,old,rel_tol=2e-12,abs_tol=2e-14),(new,old)
    else:
        assert new==old


if __name__=='__main__':
    p=argparse.ArgumentParser()
    actions=p.add_mutually_exclusive_group(required=True)
    actions.add_argument('--write',action='store_true')
    actions.add_argument('--check',action='store_true')
    args=p.parse_args()
    result=calculate()
    path=HERE/'ordered_results.json'
    if args.write:
        path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    else:
        compare(result,json.loads(path.read_text(encoding='utf8')))
        print('3720 ordered Fock check passed')
