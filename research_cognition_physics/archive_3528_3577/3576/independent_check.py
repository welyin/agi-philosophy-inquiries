"""Two-component loss-balance and a two-time counting test in the horizontal guide."""
import json
import math
from pathlib import Path
import sys

import numpy as np


H = 6.62607015e-34
MASS = 38.96370649*1.66053906660e-27
OMEGA = 2*math.pi*2.2
L1,L2 = 7e-28,1e-29  # common factorial convention, cm^6/s
WIDTH=2.e-6


def two_time(ms):
    time=ms*.001
    hbar=H/(2*math.pi)
    time_eff=math.sin(OMEGA*time)/OMEGA
    c=WIDTH**2*MASS/(hbar*time_eff)
    hs=math.sqrt(2*c/math.pi)
    numerical=[]
    for n in [24,48]:
        x,w=np.polynomial.legendre.leggauss(n)
        kernel=np.exp(-1j*c*x[:,None]*x[None,:])*np.sqrt(w[:,None]*w[None,:])
        numerical.append(float(np.linalg.svd(kernel,compute_uv=False)[0]*hs/2))
    assert abs(numerical[0]-numerical[1])<1e-12 and numerical[-1]<hs
    gaussian_fraction=math.erf(math.sqrt(2))
    return dict(time_ms=ms, horizontal_trap_phase=OMEGA*time,
                rms_product_min_um2=hbar*time_eff/(2*MASS)*1e12,
                equal_1_over_e2_radius_min_um=math.sqrt(2*hbar*time_eff/MASS)*1e6,
                norm_HS_upper=hs, integral_operator_norm=numerical[-1],
                equal_initial_final_full_fractions_ceiling=(1+hs)/2,
                gaussian_window_example_initial_fraction=gaussian_fraction,
                detection_weight_upper_if_both_report_same_gaussian=(1+hs-gaussian_fraction)/gaussian_fraction)


def compute():
    ratio=L1/L2
    composition=.7
    central_pure_ratio=math.sqrt(1/ratio)
    loss_fraction=1-1/(ratio*composition**2)
    lower_fraction=1-4/(ratio*composition**2)
    kinematic=[two_time(t) for t in [4.,7.,10.]]
    assert 2*central_pure_ratio<.24 and lower_fraction>.88
    return dict(pure_rate_ratio=ratio,pure_ratio_fixed=central_pure_ratio,
                maximum_width_box_ratio=[central_pure_ratio/2,2*central_pure_ratio],
                composition_example=composition,
                other_share_of_state2_loss_at_balance=[lower_fraction,loss_fraction],
                required_normalized_third_density_moment_2_over_1_for_pure_only=[ratio*composition**2/4,ratio*composition**2],
                liberation=kinematic)


def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:compare(x[k],y[k])
    elif isinstance(x,list):
        assert len(x)==len(y)
        for i,j in zip(x,y):compare(i,j)
    else:
        assert math.isclose(x,y,rel_tol=2e-11,abs_tol=1e-13)


if __name__=="__main__":
    result=compute()
    dest=Path(__file__).with_name('independent_results.json')
    if sys.argv[1:]==['--check']:
        compare(result,json.loads(dest.read_text(encoding='utf8')))
        print('3576 independent OK')
    elif not sys.argv[1:]:
        dest.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    else:
        raise SystemExit('use --check or no argument')
