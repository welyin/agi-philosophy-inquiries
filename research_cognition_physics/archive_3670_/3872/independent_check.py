"""Cross-axis work, phase averaging and explicit two-mode covariance witnesses."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
H=6.62607015e-34
KB=1.380649e-23


def run():
    p=json.loads((HERE/'independent_inputs.json').read_text(encoding='utf8'))
    nx,ny=p['nx'],p['ny']
    fx,fy=p['fx_Hz'],p['fy_Hz']
    envelope=np.sqrt(nx*ny)
    shift=fx-fy
    beam=np.array([[1.,1.],[-1.,1.]])/np.sqrt(2)
    H0=np.diag([fx,fy])
    estimates={}
    for tag,c in [('independent',0.),('in_phase',envelope),('opposite_phase',-envelope)]:
        cov=np.array([[nx,c],[c,ny]])
        assert np.linalg.eigvalsh(cov).min()>-1e-12
        out=beam@cov@beam.T
        work=float(np.trace(H0@(out-cov)))
        analytic=shift*((ny-nx)/2+c)
        assert abs(work-analytic)<2e-10
        estimates[tag]={'occupations_after':np.diag(out).tolist(),'work_over_h_Hz':work,
                        'work_J':work*H,'P_joint_vacuum_for_specified_gaussian_state':
                        float(1/np.linalg.det(np.eye(2)+cov))}
    lo=lambda f,n: H*f/(KB*np.log1p(1/n))*1e6
    temps={}
    for key in ['x','y']:
        f=p['f'+key+'_Hz']
        n=p['n'+key]
        df=p['reported_frequency_width_Hz']
        dn=p['n'+key+'_reported_width']
        temps[key]=[lo(f-df,n-dn),lo(f,n),lo(f+df,n+dn)]
    return {'upper_bound_on_abs_normal_cross_moment':envelope,
            'test_states':estimates,'Gibbs_equivalent_temperature_micokelvin_boxes':temps,
            'beat_period_us':1e6/abs(shift),
            'rms_gaussian_timing_error_us_for_90_percent_visibility':
            1e6*np.sqrt(-2*np.log(p['target_relative_phase_visibility']))/(2*np.pi*abs(shift))}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    out=run();p=HERE/'independent_results.json'
    if args.check:
        def compare(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for k in a:compare(a[k],b[k])
            else:np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-25)
        compare(out,json.loads(p.read_text(encoding='utf8')))
        print('3872 independent: phase-sensitive joint work and timing uncertainty checked')
    else:p.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
