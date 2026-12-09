"""Endpoint-closed optical lines and the resolution needed for a mass-defect force difference."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def calculate():
    h=6.62607015e-34; c=299792458.
    nu_clock=429228004229873.
    m=86.9088775*1.66053906892e-27
    bloch=867.7461
    d=c/(2*368554825.9e6)
    ratio=h*nu_clock/(m*c*c)
    df=ratio*bloch
    tau=20.
    lines=[]
    for b in (0.,df,df+0.000001):
        # Rest-subtracted energies. A genuinely nonuniform band can also satisfy endpoint closure.
        eg=np.array([0.,bloch])
        ee=eg+np.array([0.,b])
        nu=ee[None,:]-eg[:,None]
        fe=nu[0,1]-nu[0,0]
        fg=nu[0,1]-nu[1,1]
        car=nu[1,1]-nu[0,0]
        cycle=nu[0,0]+nu[1,1]-nu[0,1]-nu[1,0]
        assert abs(cycle)<1e-12 and abs((fe-fg)-car)<1e-12
        lines.append(dict(differential_shift_set_Hz=b,detuning_Hz=nu.tolist(),
                          endpoint_closure_Hz=cycle,inferred_F_difference_over_h_times_d=fe-fg))
    phase=2*math.pi*tau*df
    # Ideal two independent Ramsey fringe populations, identical T, contrast and N per line.
    N1=math.ceil(2/phase**2)
    N_decay=math.ceil(2*math.exp(2)/phase**2)
    return dict(cell_m=d, mass_defect_ratio=ratio,differential_Hz=df,
                one_bloch_sigma_over_shift=.0004/df,phase_20s_rad=phase,
                ideal_atoms_per_line_unit_SNR=N1, contrast_1_over_e_atoms_per_line=N_decay,
                span_1mm_in_sites=.001/d,gradient_fraction_per_mm=df/nu_clock*.001/d,
                same_phase_optical_path_m=phase*(c/nu_clock)/(2*math.pi),examples=lines)


def verify(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: verify(a[k],b[k])
    elif isinstance(a,list) and a and isinstance(a[0],dict):
        assert len(a)==len(b)
        for x,y in zip(a,b): verify(x,y)
    else: np.testing.assert_allclose(a,b,rtol=1e-11,atol=3e-13)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    res=calculate()
    target=Path(__file__).with_name('independent_results.json')
    if args.check: verify(res,json.loads(target.read_text(encoding='utf8')))
    else: target.write_text(json.dumps(res,indent=2)+'\n',encoding='utf8')
