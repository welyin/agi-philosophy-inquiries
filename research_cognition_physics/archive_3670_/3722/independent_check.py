"""Closed no-click survival, signed first marks and two different terminal clocks."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def exponential_integral(rate,time):
    return -math.expm1(-rate*time)/rate if rate else time


def calculate():
    inp = json.loads((HERE/'inputs.json').read_text(encoding='utf-8-sig'))
    rb = json.loads((HERE/inp['rb_scale']).read_text(encoding='utf-8-sig'))['values']
    gamma = 2*math.pi*rb['native_linewidth_Hz']
    cavity = 1/(1+(rb['frequency_Hz']/rb['cavity_HWHM_Hz'])**2)
    a = gamma*inp['C']*cavity/2
    eta = inp['per_color_counter_efficiency']
    k = a*eta
    horizon = inp['deadline_s']
    quantum = rb['h_Js']*rb['frequency_Hz']
    n0 = nb = 1/math.expm1(quantum/(rb['kB_J_K']*rb['initial_T_uK']*1e-6))
    unobserved_up = (1-eta)*a+gamma*nb
    linear = gamma+2*k
    speed = math.hypot(linear,math.sqrt(8*k*unobserved_up))
    pos = 2*unobserved_up/(linear+speed)
    neg = -(linear+speed)/(4*k)
    r = (n0-pos)/(n0-neg)
    rate = k*(2*pos+1)
    assert abs(r)<1

    def survival(t):
        return (1-r)*math.exp(-rate*t)/(1-r*math.exp(-speed*t))

    def conditional_occupation(t):
        z=r*math.exp(-speed*t)
        return (pos-z*neg)/(1-z)

    def moment(p,additional_rate=0):
        # Absolute-convergent expansion of (1-r exp(-speed*t))^-p.
        count=32
        terms=[(j+1 if p==2 else 1)*r**j*exponential_integral(p*rate+j*speed+additional_rate,horizon)
               for j in range(count)]
        s=abs(r)
        tail=s**count/(1-s) if p==1 else s**count*((count+1)-count*s)/(1-s)**2
        error=(1-r)**p*horizon*math.exp(max(0,-additional_rate*horizon))*tail
        return (1-r)**p*math.fsum(terms),error

    sh = survival(horizon)
    i1,e1 = moment(1)
    i2,e2 = moment(2)
    i1minus,em = moment(1,gamma)
    i1plus,ep = moment(1,-gamma)
    total_error = max(e1,e2,em,ep)
    assert total_error<1e-16
    adaptive_first,replay_first = k*i1,k*i2
    adaptive_click,replay_click = 1-sh,(1-sh**2)/2
    tagged_mean,tagged_click = sh*adaptive_first,sh*adaptive_click
    var_f=adaptive_click-adaptive_first**2
    var_r=replay_click-replay_first**2
    contrast=adaptive_first-replay_first
    count3 = math.ceil(9*(var_f+var_r)/contrast**2)
    mismatch_n95 = math.ceil(math.log(.05)/math.log1p(-tagged_click))

    # Integrate unnormalized conditional occupation via the survival derivative.
    no_click_occupation_integral=(1-sh)/(2*k)-i1/2
    u_inf=nb+a/gamma
    open_occupation_integral=u_inf*i1+(n0-u_inf)*i1minus
    optical_input=a*i1
    bath_on_f=gamma*(no_click_occupation_integral-nb*i1)
    bath_on_r=gamma*(open_occupation_integral-nb*i1)
    stop_f,stop_r = n0+optical_input-bath_on_f, n0+optical_input-bath_on_r
    stop_gap=stop_f-stop_r
    common_at_H=nb+(n0-nb)*math.exp(-gamma*horizon)+a*math.exp(-gamma*horizon)*i1plus
    p_initial_one=n0/(1+n0)**2
    all_jump_rate_at_one=3*a+gamma*(1+3*nb)
    first_physical_jump_blue=p_initial_one*k*exponential_integral(all_jump_rate_at_one,horizon)
    # Fixed external time and stop-event time must not be confused.
    assert abs(conditional_occupation(0)-n0)<1e-14 and stop_gap>0 and contrast>0
    assert stop_f>common_at_H and stop_r>common_at_H
    return {'optical_and_bath_scale':{'optical_a_per_s':a,'observed_imbalance_k_per_s':k,
                'damping_per_s':gamma,'initial_and_bath_occupation':n0,'energy_per_quantum_J':quantum},
            'closed_survival':{'no_click_at_H':sh,'E_gate_seconds':i1,'integral_square_survival_seconds':i2,
               'conditioned_occupation_at_H_no_click':conditional_occupation(horizon),
               'integrals_absolute_series_tail_upper_s':total_error},
            'equal_mean_work_both_arms':{'optical_net_quanta':optical_input,'detected_all_net':k*i1,
               'mean_optical_work_J':quantum*optical_input},
            'only_one_mark_per_trial':{'F_first_red_minus_blue':adaptive_first,'R_first_red_minus_blue':replay_first,
               'signed_gap':contrast,'any_first_mark_F_R':[adaptive_click,replay_click],
               'signed_timeout_flag_times_first_colour_F_R':[0,tagged_mean],
               'any_current_click_on_controller_timeout_F_R':[0,tagged_click],
               'trials_per_arm_for_three_model_SE_first_colour':count3,
               'clean_replay_trials_for_95pct_chance_one_timeout_flag_with_actual_mark':mismatch_n95},
            'strict_cooling_subset_in_true_feedback':{'event':'n initially 1; earliest jump of any optical or thermal kind before deadline is a detected blue photon',
               'probability_lower_bound_on_losing_at_least_one_quantum':first_physical_jump_blue,
               'all_detected_blue_first_probability_includes_other_histories':(adaptive_click-adaptive_first)/2},
            'atomic_and_bath_clocks':{'terminal_occupation_at_own_stop_F_R':[stop_f,stop_r],
               'bath_net_out_of_mode_before_own_stop_F_R':[bath_on_f,bath_on_r],
               'own_stop_occupation_gap':stop_gap,
               'own_stop_plus_common_dark_delay_s_and_gap':[[delay,stop_gap*math.exp(-gamma*delay)]
                   for delay in inp['optional_post_gate_readout_delays_s']],
               'common_calendar_H_occupation_identical':common_at_H,
               'bath_net_out_of_mode_up_to_common_H_identical': n0+optical_input-common_at_H}}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:compare(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for left,right in zip(a,b):compare(left,right)
    elif isinstance(a,str):
        assert a==b
    else:
        assert math.isclose(a,b,rel_tol=2e-12,abs_tol=1e-90),(a,b)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    flags=parser.add_mutually_exclusive_group(required=True)
    flags.add_argument('--write',action='store_true')
    flags.add_argument('--check',action='store_true')
    args=parser.parse_args()
    output=HERE/'independent_results.json'
    results=calculate()
    if args.write:
        output.write_text(json.dumps(results,indent=2)+'\n',encoding='utf8')
    else:
        compare(results,json.loads(output.read_text(encoding='utf8')))
        print('3722 independent closed infinite-Fock survival and stopping-clock checks passed')
