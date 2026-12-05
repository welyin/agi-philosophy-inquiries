"""Finite Fock-space audit of a two-frequency, heralded Raman transfer."""

import argparse
import cmath
import hashlib
import itertools
import json
import math
from pathlib import Path


def number_pulse(n, x, phase):
    # Index is occupation in pump 0. Pump 1 carries the phase.
    return [math.sqrt(math.comb(n,k)*x**k*(1-x)**(n-k)) *
            cmath.exp(1j*(n-k)*phase) for k in range(n+1)]


def absorb(state, branch, gain, time=None):
    n = len(state)-1
    result = []
    for k in range(n):
        pre = k + (branch==0)
        occupied = pre if branch==0 else n-pre
        y = gain*math.sqrt(occupied)
        result.append(state[pre] * (math.sin(time*y) if time is not None else y))
    return result


def inner(a,b):
    return sum(x.conjugate()*y for x,y in zip(a,b))


def comparison(a,b):
    p0, p1 = inner(a,a).real, inner(b,b).real
    return p0,p1,abs(inner(a,b))/math.sqrt(p0*p1)


def rounded(value):
    if isinstance(value, dict):
        return {key: rounded(entry) for key,entry in value.items()}
    if isinstance(value,(tuple,list)):
        return [rounded(entry) for entry in value]
    return round(value,11) if isinstance(value,float) else value


def run():
    n, x, phase = 10,.8,.37
    gains = [.5,1.]
    state = number_pulse(n,x,phase)
    residual = [absorb(state,j,gains[j]) for j in range(2)]
    ideal = comparison(*residual)
    assert abs(ideal[0]-2.0)<1e-12 and abs(ideal[1]-2.0)<1e-12
    assert abs(ideal[2]-1)<1e-12
    assert abs(inner(*residual)/2-cmath.exp(1j*phase))<1e-12
    fock = [0j]*(n+1)
    fock[8] = 1.
    fock_stats = comparison(*[absorb(fock,j,gains[j]) for j in range(2)])
    assert abs(fock_stats[0]-2)<1e-12 and abs(fock_stats[1]-2)<1e-12 and fock_stats[2]==0
    after = {}
    for uses in range(1,5):
        expected = math.prod(range(n-uses+1,n+1))*(.2/n)**uses
        target = number_pulse(n-uses,x,phase)
        for history in itertools.product(range(2),repeat=uses):
            vector = state
            for j in history:
                vector = absorb(vector,j,gains[j]/math.sqrt(n))
            predicted = math.sqrt(expected)*cmath.exp(1j*sum(history)*phase)
            assert max(abs(v-predicted*t) for v,t in zip(vector,target)) < 2e-12
        after[str(uses)] = expected
    theta_max=.5
    t = theta_max / math.sqrt(n)
    a,b = [absorb(state,j,gains[j],time=t) for j in range(2)]
    p0,p1,vis = comparison(a,b)
    # Bell-pair overlap conditional on success, calibrated output phase.
    f_bell=(p0+p1+2*abs(inner(a,b)))/(2*(p0+p1))
    rel_bound = theta_max**2/6
    for vector,ref in zip((a,b),residual):
        err = [v-t*r for v,r in zip(vector,ref)]
        assert math.sqrt(inner(err,err).real) <= rel_bound*t*math.sqrt(2.)
    short_p=t*t*2
    assert short_p*(1-rel_bound)**2<=min(p0,p1)<=max(p0,p1)<=short_p
    r=.84
    return rounded({'scales':{'N':n,'mode0_fraction':x,'relative_phase_rad':phase,
                'per_photon_gains':gains,'physical_drive_beat_MHz':12.6},
                'annihilation_before_Herald_normalization':{'phase_state_p0_p1_visibility':ideal,
                            'Fock_8_2_p0_p1_visibility':fock_stats,
                            'same_binomial_energy_histogram_phase_twirl_visibility':0.},
                'joint_probability_first_k_successes_fixed_normalization':after,
                'finite_Rabi_example':{'gmax_t_sqrtN':theta_max,'single_clock_t_in_inverse_gmax':t,
                            'p0':p0,'p1':p1,'residual_visibility':vis,'Bell_conditional_F':f_bell,
                            'ideal_linear_p0_p1':short_p,
                            'universal_partner_conditional_trace_distance_upper':rel_bound/(1-rel_bound),
                            'universal_success_bounds':[short_p*(1-rel_bound)**2,short_p]},
                'phase_only_alternatives':{'one_use_F':(1+r)/2,'phase_abs_rad':math.acos(r),
                         'two_GHZ_XX_shared':2*r*r-1,'two_GHZ_XX_fresh':r*r,
                         'two_swap_sector_XX_shared':1.,'two_swap_sector_XX_fresh':r*r},
                'pump_energy_standard_deviation_over_h_MHz':12.6*math.sqrt(n*x*(1-x)),
                'Stute_2_to_4_us':{'conditional_process_fidelity':.92,'one_sd':.02,
                                     'detected_efficiency':.0004},
                'source':'https://arxiv.org/pdf/1301.0490'})


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    payload=(json.dumps(run(),sort_keys=True,indent=2)+'\n').encode()
    target=Path(__file__).with_name('independent_results.json')
    if parser.parse_args().check:
        if payload!=target.read_bytes():
            raise SystemExit('archived results differ')
    else:
        target.write_bytes(payload)
    print(hashlib.sha256(payload).hexdigest()[:12])
