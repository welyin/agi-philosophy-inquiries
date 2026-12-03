"""Equal-time effect tests and independent pole-charge closure for round 1936."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import numpy as np


def odds(x):
    return (1+x)/(1-x)


def ratios(s,l):
    return np.array([odds(l)/odds(s), 1/(odds(l)*odds(s))])


def measured(s):
    l=(.003322,.000058,.000047)
    corners=np.array([ratios(s[0]+i*math.hypot(*s[1:]),l[0]+j*math.hypot(*l[1:]))
                      for i,j in itertools.product([-1,1],repeat=2)])
    return {'A_S':list(s),'A_L':list(l),'DR_CPT_then_DR_T_CP':ratios(s[0],l[0]).tolist(),
            'one_marginal_width_rect_min':corners.min(axis=0).tolist(),
            'one_marginal_width_rect_max':corners.max(axis=0).tolist()}


def tag_effect(a,b,z,phase):
    w=z*math.sqrt(a*b)*np.exp(1j*phase)
    return np.array([[a,w],[w.conjugate(),b]])


def c_value(a,b):
    singlet = np.array([0,1,-1,0])/math.sqrt(2)
    return float(2*(singlet@np.kron(a,b)@singlet).real)


def foil(theta,strength):
    s,l=-.0038,.003322
    a=tag_effect((1+s)/2,(1+l)/2,strength,0)
    b=tag_effect((1-s)/2,(1-l)/2,strength,math.pi+theta)
    # Fixed total decay effect in an orthonormal two-pole illustrative model.
    g_long=8.954e-11/5.116e-8
    completion=np.diag([1.,g_long])-.0001*(a+b)
    assert np.min(np.linalg.eigvalsh(completion))>0
    late=ratios((a[0,0]-b[0,0]).real,(a[1,1]-b[1,1]).real)
    x,y = a/np.trace(a), b/np.trace(b)
    cxx,cyy,cxy = c_value(x,x),c_value(y,y),c_value(x,y)
    assert abs(cxy-(1-np.trace(x@y).real))<1e-14
    distance=.5*sum(abs(np.linalg.eigvalsh(np.eye(2)-x-y)))
    assert abs(distance**2-(1-cxy-(cxx+cyy)/2))<1e-14
    return {'C_plusplus':cxx,'C_minusminus':cyy,'C_plusminus':cxy,
            'prepared_vs_reverse_filter_distance':distance,'both_late_ratios':late.tolist()}


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):
        return [clean(v) for v in x]
    if isinstance(x,float):
        return 0. if abs(x)<1e-13 else round(x,12)
    return x


def run():
    gamma_ratio=8.954e-11/5.116e-8
    w=8.954e-11*.5293e10
    short=1.01*.01*math.hypot((1-gamma_ratio)/2,w)
    late=math.exp(-47*(1-gamma_ratio)/2)
    beta=1000*late
    return clean({'round':1936,
            'disjoint_2001_2002_KS_crash_plus_KTeV':measured((.0015,.0096,.0029)),
            'combined_KS_includes_same_running_period_plus_KTeV':measured((-.0038,.0050,.0026)),
            'KLOE_double_ratios_central_stat_syst':{'CPT':[1.005,.029,.019],
                                                      'T_CP':[.979,.028,.019]},
            'same_partial_widths_competitors':{
                'sharp_aligned':foil(0,1),'sharp_twisted':foil(math.pi/3,1),
                'incoherent_same_diagonal':foil(0,0)},
            'window_budgets':{'t_in_tauS':.01,'max_pole_projector_norm':1.01,
                'equal_time_within_window_absolute_error_per_C':2*short+short**2,
                '47tauS_short_long_amplitude':late,'assumed_partial_width_amplitude_ratio_cap':1000,
                'four_width_ratio_relative_error_if_cap_holds':((1+beta)/(1-beta))**4-1},
            'sources':['https://arxiv.org/abs/2211.12377','https://arxiv.org/abs/hep-ex/0601026',
                       'https://arxiv.org/abs/1806.08654','https://arxiv.org/abs/hep-ex/0202016']})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    wire=(json.dumps(run(),sort_keys=True,indent=2)+'\n').encode()
    dest=Path(__file__).with_name('independent_results.json')
    if parser.parse_args().check:
        if dest.read_bytes()!=wire:
            raise SystemExit('archived data differ')
    else:
        dest.write_bytes(wire)
    print(hashlib.sha256(wire).hexdigest()[:12])
