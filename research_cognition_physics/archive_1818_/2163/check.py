"""Sharp lower bound on a specified coherent work stroke of a heralded Raman mode."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def inversion_bound(fraction, env, survival):
    gain = 1+(1-survival)*env
    return (2*fraction*survival/gain-1)/gain**2


def thermal_population_evolution(fraction, env, time, max_n=20):
    """Independent birth/death master equation; time in units of population lifetime."""
    generator = np.zeros((max_n+1,max_n+1))
    for n in range(max_n+1):
        if n:
            generator[n-1,n] = n*(1+env)
        if n < max_n:
            generator[n+1,n] = (n+1)*env
    generator -= np.diag(generator.sum(axis=0))
    # Uniformization as an explicitly stochastic Poisson sum, never invert ill-conditioned modes.
    rate = max(-np.diag(generator))
    step = np.eye(len(generator)) + generator/rate
    trajectory = np.zeros(len(generator))
    trajectory[:2] = (1-fraction, fraction)
    weight = math.exp(-rate*time)
    answer = weight * trajectory
    for k in range(1,160):
        trajectory = step @ trajectory
        weight *= rate*time/k
        answer += weight*trajectory
    assert abs(sum(answer)-1) < 2e-12
    return answer


def run():
    data = json.loads((HERE/'inputs.json').read_bytes())
    f = data['single_phonon_probability_inferred_from_authors_model']
    n_b = data['initial_thermal_mean_as_used_in_article']
    tau = data['population_lifetime_ps_fit']
    gap = data['diamond_mode_THz_rounded']*1e12*data['planck_Js_exact']
    factor = math.log((2*f+n_b)/(1+n_b))
    rows = []
    for delay in data['diagnostic_delay_ps']:
        u = math.exp(-delay/tau)
        bound = inversion_bound(f,n_b,u)
        distribution = thermal_population_evolution(f,n_b,delay/tau)
        smaller = thermal_population_evolution(f,n_b,delay/tau,max_n=12)
        assert max(abs(smaller-distribution[:len(smaller)])) < 2e-12
        assert sum(distribution[len(smaller):]) < 2e-12
        assert abs(distribution[1]-distribution[0]-bound)<1e-11
        remaining = distribution @ np.arange(len(distribution))
        assert abs(remaining-(u*f+(1-u)*n_b))<1e-11
        gain = 1+(1-u)*n_b
        r = u/gain
        for n in range(2,250):
            other = (n*r*(1-r)**(n-1) - (1-r)**n)/gain**2
            assert other >= -1/gain**2 - 1e-14
        rows.append({'ps':delay, 'sharp_swap_work_lower_in_quanta':round(bound,8),
                     'bath_mean_energy_increase_lower_in_quanta_without_read':round((1-u)*(f-n_b),8)})
    g = data['small_write_power_approximate_HBT_parameter']
    critical_mean = 1/(1+math.sqrt(1-1.5*g))
    # Two number distributions with exactly the same ideal factorial correlator g.
    examples = []
    for mean in (.30,.95):
        p2 = g*mean**2/2
        p1 = mean-2*p2
        p0 = 1-p1-p2
        assert min(p0,p1,p2)>=0 and np.isclose(2*p2/(p1+2*p2)**2,g)
        examples.append({'mean':mean,'p0_p1_p2':[round(x,9) for x in (p0,p1,p2)],
                         'swap_work_in_quanta':round(p1-p0,8)})
    return {'quantum_in_eV':round(gap/data['elementary_charge_C_exact'],9),
            'initial_swap_work_lower_eV_conditional_on_f':round((2*f-1)*gap/data['elementary_charge_C_exact'],9),
            'sharp_positive_swap_window_ps_using_fit':round(tau*factor,8),
            'window_ps_varying_only_lifetime_within_reported_bounds':
                [round(x*factor,8) for x in data['population_lifetime_ps_95_interval_only']],
            'free_decay_before_any_read':rows,
            'critical_mean_if_ideal_g2_is_0p06':round(critical_mean,9),
            'same_g2_countermodels':examples}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    check = p.parse_args().check
    got = run()
    if check:
        assert got == json.loads((HERE/'results.json').read_bytes())
        print('heralded work stroke, finite thermal window and equal-HBT countermodels verified')
    else:
        print(json.dumps(got, indent=2))
