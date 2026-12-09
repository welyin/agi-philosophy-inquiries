"""Finite interrogation of the neutral quantum oscillator without an RWA."""
import argparse
import json
from math import ceil,floor,pi,sqrt
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
N=8
OMEGA=2-sqrt(2)


def material(k,occupations):
    lines=[]
    lower=upper=mean=0.
    for charge,count in zip((-2,-2,-2,3,3),occupations):
        hopping=np.zeros((N,N),complex)
        stress=np.zeros_like(hopping)
        for j in range(N):
            phase=np.exp(2j*pi*charge*k/12) if j==N-1 else 1.
            hopping[(j+1)%N,j]=-phase
            stress[(j+1)%N,j]=-phase*sqrt(2/N)*np.cos(2*pi*(j+.5)/N)
        hopping+=hopping.T.conj().copy()
        stress+=stress.T.conj().copy()
        e,f=np.linalg.eigh(hopping)
        assert e[count]-e[count-1]>1e-9
        b=f.T.conj()@stress@f
        mean+=np.trace(b[:count,:count]).real
        lamb=np.linalg.eigvalsh(stress)
        lower+=sum(lamb[:count])
        upper+=sum(lamb[-count:])
        for out in range(count,N):
            for occ in range(count):
                w=abs(b[out,occ])**2
                if w>1e-18:
                    lines.append((float(e[out]-e[occ]),float(w)))
    assert abs(mean)<1e-12
    return lines, max(-lower,upper)


def weights(lines,t):
    def kernel(delta):
        return float(np.sinc(delta*t/(2*pi))**2)
    # Normalized by (gt)^2; sqrt(2) creation amplitude for second quantum.
    return (sum(w*kernel(e-OMEGA) for e,w in lines),
            2*sum(w*kernel(e+OMEGA) for e,w in lines))


def odd_tail(x):
    # ||Dyson_r |1,F>|| <= x^r sqrt((r+1)!)/r!, x=2 |g|t ||B||.
    bound=1.
    tail=0.
    for r in range(1,22):
        bound*=x*sqrt(r+1)/r
        if r>=3 and r%2==1:
            tail+=bound
    ratio=x*sqrt(23)/22
    assert ratio<1
    return tail+bound*ratio/(1-ratio)


def interval(prob,tol):
    a=sqrt(prob)
    return [floor(max(0.,a-tol)**2*1e14)/1e14,ceil(min(1.,(a+tol)**2)*1e14)/1e14]


def binomial_below(total,cut,p):
    term=(1-p)**total
    result=term
    for k in range(1,cut):
        term*=((total-k+1)/k)*(p/(1-p))
        result+=term
    return result


def run():
    cases={}
    gt=.02
    periods=6
    t=2*pi*periods/OMEGA
    for name,k,n in [('S0',2,(2,2,2,2,2)),('S1',4,(2,2,2,1,3))]:
        lines,norm=material(k,n)
        x=2*gt*norm
        # First factor in each time-ordered product acts on |F,1> exactly.
        # The initial moment is <B^2>=sum w; first oscillator norm is sqrt(3).
        variance=sum(w for _,w in lines)
        eps=odd_tail(x)*sqrt(3*variance/8)/norm
        universal_norm=sum(sqrt(2*m*(1-m/N)) for m in n)
        assert norm<universal_norm
        universal_eps=odd_tail(2*gt*universal_norm)*sqrt(3*variance/8)/universal_norm
        w0,w2=weights(lines,t)
        p0,p2=gt**2*w0,gt**2*w2
        e_read=interval(p0,eps)
        # Positive line weights must be invariant under reversal at fixed probe shape.
        other,other_norm=material(12-k,n)
        assert np.allclose(weights(other,t),(w0,w2)) and abs(norm-other_norm)<1e-10
        cases[name]={'physical_sector':k,'B_operator_norm':round(float(norm),10),
                     'sum_weights':round(sum(w for _,w in lines),10),
                     'resonant_strength':round(sum(w for e,w in lines if abs(e-OMEGA)<1e-10),10),
                     'leading_P0':round(p0,12),'leading_P2':round(p2,12),
                     'all_orders_amplitude_error_upper':round(eps,12),
                     'exact_P0_bounds':e_read,'exact_P2_bounds':interval(p2,eps),
                     'trace_only_P0_bounds':interval(p0,universal_eps)}
    assert cases['S1']['exact_P0_bounds'][0]>cases['S0']['exact_P0_bounds'][1]
    gap=cases['S1']['exact_P0_bounds'][0]-cases['S0']['exact_P0_bounds'][1]
    total,cut=100000,6
    p_upper=cases['S0']['exact_P0_bounds'][1]
    p_lower=cases['S1']['exact_P0_bounds'][0]
    return {'omega_in_J_over_hbar':round(OMEGA,12),'oscillator_periods':periods,
            'time_in_hbar_over_J':round(t,10),'gt_over_hbar':gt,'g_over_J':round(gt/t,12),
            'models':cases,'gap_between_rigorous_P0_intervals':round(gap,12),
            'binomial_measurement_design':{'trials':total,'min_empty_outcomes_to_select_S1':cut,
                'false_positive_upper':round(1-binomial_below(total,cut,p_upper+1e-13),8),
                'false_negative_upper':round(binomial_below(total,cut,p_lower-1e-13),8)}}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    result=run()
    file=HERE/'independent_results.json'
    if args.check:
        assert json.loads(file.read_text(encoding='utf-8'))==result
        print('3170 independent OK')
    else:
        file.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
