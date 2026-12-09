"""Total survival width from the same scalar current, independent of missing-energy tagging."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def calculate():
    alpha=1/137.035999177
    mass_eV=510998.95069
    hbar_eVs=6.582119569e-16
    oPs_mass_over_2me=1-alpha**2/8
    baseline=7.039979
    baseline_uncertainty=0.000011
    experiments={'vacuum_Vallery':(7.0404,math.hypot(.0010,.0008)),
                 'Kataoka_four_measurement_combination':(7.0401,.0007)}
    rows=[]
    for charge in (0,3e-5,1e-4,1e-3):
        beta=math.sqrt(max(0.,1-(charge/oPs_mass_over_2me)**2))
        extra=mass_eV/hbar_eVs/1e6*alpha**5*charge**2*beta**3/12
        total=baseline+extra
        rows.append(dict(charge=charge,width_per_us=extra,
                         physical_branch=extra/total,total_rate=total,
                         fractional_change=extra/baseline,
                         lifetime_ns=1000/total,
                         residual_widths={tag:(val-total)/math.hypot(err,baseline_uncertainty)
                                          for tag,(val,err) in experiments.items()}))
    # Follow survival dynamics with a measured time-dependent pickoff, using three-photon events only.
    t=np.linspace(0,1.0,1001)
    pick=.03*np.exp(-t/.1)+.004
    cum=.003*(-np.expm1(-t/.1))+.004*t
    total=rows[-1]['total_rate']
    logyield=math.log(baseline)-total*t-cum
    visible_slope=-np.gradient(logyield,t)[1:-1]-pick[1:-1]
    assert np.max(abs(visible_slope-total)) < 5.1e-7
    return dict(rows=rows,trial_pickoff_slope_max_error=float(np.max(abs(visible_slope-total))))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    result=calculate()
    path=Path(__file__).with_name('independent_results.json')
    if args.check:
        old=json.loads(path.read_text(encoding='utf8'))
        assert len(old['rows'])==len(result['rows'])
        for a,b in zip(old['rows'],result['rows']):
            assert a.keys()==b.keys()
            for k in a:
                if k=='residual_widths':
                    assert a[k].keys()==b[k].keys()
                    for tag in a[k]:
                        np.testing.assert_allclose(a[k][tag],b[k][tag],rtol=1e-10,atol=2e-13)
                else:
                    np.testing.assert_allclose(a[k],b[k],rtol=1e-10,atol=2e-13)
        assert abs(old['trial_pickoff_slope_max_error']-result['trial_pickoff_slope_max_error'])<2e-11
    else:
        path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
