"""Compare linear spectra and energy flow with the two-click signal of the same optical port."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
H=6.62607015e-34
KB=1.380649e-23


def stationary(cut, up, down, reset, ancilla):
    n=np.arange(cut)
    L=np.zeros((cut,cut))
    for i in range(cut-1):
        L[i+1,i]=up*(i+1)
        L[i,i]-=up*(i+1)
        L[i,i+1]=down*(i+1)
        L[i+1,i+1]-=down*(i+1)
    geo=(1-2/3)*(2/3)**n
    target=geo/geo.sum() if ancilla=='geometric' else (n==2).astype(float)
    L+=reset*(target[:,None]-np.eye(cut))
    L[-1]=1.
    rhs=np.zeros(cut);rhs[-1]=1.
    rho=np.linalg.solve(L,rhs)
    assert np.min(rho)>-1e-12
    return [float(n@rho),float((n*(n-1))@rho)]


def run():
    p=json.loads((HERE/'independent_inputs.json').read_text(encoding='utf8'))
    f=p['example_frequency_Hz']
    mean=p['target_mean']
    temp=p['temperature_nK_at_critical']
    gamma=p['thermal_number_relaxation_per_s']
    r=p['swap_rate_per_s']
    nT=1/np.expm1(H*f/(KB*temp*1e-9))
    pump=gamma*(mean-nT)
    up=gamma*nT+pump
    down=gamma*(nT+1)+pump
    linewidth=gamma/2+r
    x=(gamma+r)*p['bin_width_s']
    window=2*(x+np.expm1(-x))/x**2
    output={}
    for key,target_m2 in [('geometric',2*mean**2),('number_two',mean*(mean-1))]:
        m2=(4*up*mean+r*target_m2)/(2*gamma+r)
        vals=[stationary(c,up,down,r,key) for c in p['counter_cutoffs']]
        np.testing.assert_allclose(vals[-1],[mean,m2],atol=1e-8,rtol=0)
        output[key]={'mean':mean,'mean_factorial_two':m2,
                     'g2_blue_zero':m2/mean**2,
                     'g2_blue_1ms_bin':1+(m2/mean**2-1)*window,
                     'truncated_checks':vals}
    return {'atomic_thermal_mean':nT,'red_blue_count_ratio':(mean+1)/mean,
            'mean_red_counts_per_s_ideal':pump*(mean+1),
            'mean_blue_counts_per_s_ideal':pump*mean,
            'mean_heat_current_into_atomic_bath_W':H*f*gamma*(mean-nT),
            'linewidth_HWHM_Hz':linewidth/(2*np.pi),
            'net_energy_current_from_auxiliary_swaps_W':0.,'stationary':output}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    ans=run(); dest=HERE/'independent_results.json'
    if args.check:
        old=json.loads(dest.read_text(encoding='utf8'))
        def compare(x,y):
            if isinstance(x,dict):
                assert x.keys()==y.keys()
                for k in x:compare(x[k],y[k])
            else:np.testing.assert_allclose(x,y,rtol=1e-9,atol=1e-24)
        compare(ans,old);print('3869 independent: moments, heat, linewidth and two-click holdout verified')
    else:dest.write_text(json.dumps(ans,indent=2)+'\n',encoding='utf8')
