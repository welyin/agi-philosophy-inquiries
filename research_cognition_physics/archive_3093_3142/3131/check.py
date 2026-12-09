"""Recompute two line centres and cross-filling predictions from source tables."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def line_center(rows, center_range, degree, trim):
    # Remove the fitted polynomial by orthogonal projection. For each Lorentzian
    # the amplitude is then a one-parameter least-squares fit on the same data.
    data=np.asarray(rows,dtype=float)
    if trim:
        data=data[1:-1]
    x,y=data.T
    z=(x-x.mean())/(x.max()-x.min())
    design=np.vander(z,N=degree+1,increasing=True)
    q,_=np.linalg.qr(design)
    residual=y-q@(q.T@y)
    centers=np.arange(center_range[0],center_range[1]+.00004,.0001)
    widths=np.linspace(.012,.048,49)
    best=None
    for center in centers:
        profiles=1/(1+(2*(x[:,None]-center)/widths[None,:])**2)
        profiles-=q@(q.T@profiles)
        dot=residual@profiles
        norm=(profiles**2).sum(axis=0)
        gain=np.maximum(dot,0.)**2/norm
        i=int(np.argmax(gain))
        if best is None or gain[i]>best[0]:
            best=(gain[i],center,widths[i])
    assert best[0]>0 and center_range[0]+1.e-5<best[1]<center_range[1]-1.e-5
    return round(float(best[1]),5),round(float(best[2]),5)


def calc(d):
    selections=[('low','2_7_low_raw',(.210,.234)),('high','2_7_high_raw',(.618,.647)),
                ('quarter','1_4_high_PL_subtracted',(.672,.699))]
    fit={}
    for name,key,interval in selections:
        degrees=[0,1] if name=='quarter' else [1,2]
        default=degrees[0]
        center,width=line_center(d[key],interval,default,False)
        tests=[line_center(d[key],interval,deg,trim)[0] for deg in degrees for trim in (False,True)]
        fit[name]={'center_meV':center,'profile_FWHM_meV':width,
                   'analysis_envelope_center_meV':[min(tests),max(tests)]}
    low,high,quarter=(fit[k]['center_meV'] for k in ('low','high','quarter'))
    scaling=math.sqrt(8/7)
    obs,err,parton,ed=[d['one_quarter_normalized_source'][i] for i in (1,2,4,5)]
    hi_box=fit['high']['analysis_envelope_center_meV']
    q_box=fit['quarter']['analysis_envelope_center_meV']
    ratio=math.sin(math.radians(15))/math.sin(math.radians(10))
    spins={}
    for name,inv_filling in [('2_7',7/2),('2_9',9/2),('1_4',4.)]:
        field=inv_filling-4.
        spins[name]=[-2*int(np.sign(field)) if field else 'unfixed_low_continuum',-2]
    assert abs(quarter-d['one_quarter_fit_peak_center'][0])<.002
    return {'fitted_lines':fit,'ratio_high_low_at_two_sevenths':round(high/low,8),
            'separation_meV':round(high-low,8),
            'predicted_quarter_gap_meV_constant_dimensionless_high_branch':round(high*scaling,8),
            'measured_quarter_minus_predicted_meV':round(quarter-high*scaling,8),
            'fractional_change_in_dimensionless_high_gap':round(quarter/(high*scaling)-1,8),
            'dimensionless_change_analysis_envelope':[round(q_box[0]/(hi_box[1]*scaling)-1,8),
                                                        round(q_box[1]/(hi_box[0]*scaling)-1,8)],
            'quarter_wEc_units':{'observed':obs,'published_exp_width':err,
                                'ED_residual_in_experimental_widths':round((obs-ed)/err,6),
                                'parton_residual_in_experimental_widths':round((obs-parton)/err,6)},
            'density_residue_ratio_if_only_q_changes':round(ratio**4,7),
            'parton_low_and_high_azimuthal_spins':spins}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    result=calc(json.loads((ROOT/'inputs.json').read_text(encoding='utf-8')))
    target=ROOT/'results.json'
    if args.check:
        assert json.loads(target.read_text(encoding='utf-8'))==result
        print('3131: independent fits, two chiralities, cross-filling scale and density residue verified')
    else:
        target.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')

