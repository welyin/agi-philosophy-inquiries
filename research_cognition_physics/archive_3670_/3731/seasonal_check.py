"""Test a fixed astronomical forecast against the published Borexino 30-day counts."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import urllib.request

import numpy as np
from numpy.polynomial.legendre import leggauss

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'seasonal_results.json'
URL='https://borex.lngs.infn.it/wp-content/uploads/OpenData/Eccentricity_Data_Fig4.txt'
SHA='df9d1e23c0a798cbf61f747086089b6b03d5c5f8f1486708b06ac21a3956fcd9'
ECC=0.0167
PERIOD=365.2596
T_PERI=23.
RATE=25.6


def orbital(mean_anomaly):
    # r in semimajor-axis units, normalized to the time average of r^-2.
    E=np.array(mean_anomaly,dtype=float,copy=True)
    for _ in range(5):
        E-=(E-ECC*np.sin(E)-mean_anomaly)/(1-ECC*np.cos(E))
    return math.sqrt(1-ECC**2)/(1-ECC*np.cos(E))**2


def template(t, average):
    if not average:
        return RATE*(orbital(math.tau*(t-T_PERI)/PERIOD)-1)
    nodes,weights=leggauss(16)
    phases=math.tau*(t[:,None]+15*nodes[None,:]-T_PERI)/PERIOD
    return RATE*((orbital(phases)@weights)/2-1)


def estimate(rows, average=True):
    t,rate,sigma,trend=rows.T
    f=template(t, average)
    design=np.column_stack((np.ones(len(t)),f))
    wd=design/sigma[:,None]
    y=(rate-trend)/sigma
    cov=np.linalg.inv(wd.T@wd)
    coeff=cov@(wd.T@y)
    gain,un=float(coeff[1]),float(np.sqrt(cov[1,1]))
    return {'count':len(t),'first_last_day':[t[0],t[-1]],'gain':gain,'gain_stat_sigma':un,
            'offset_cpd_per_100t':coeff[0],'fit_chi2':sum((y-wd@coeff)**2),
            'dof':len(t)-2,'one_minus_gain_stat_pulls':(1-gain)/un}


def calc(raw):
    digest=hashlib.sha256(raw).hexdigest()
    assert digest==SHA, f'Unregistered source bytes: {digest}'
    source_text=raw.decode('ascii')
    rows=np.loadtxt(io.StringIO(source_text))
    assert rows.shape[1]==4
    rows=rows[rows[:,2]>0]
    m=rows[:,0]<5*PERIOD
    f=estimate(rows[m]); q=estimate(rows[~m]); all_data=estimate(rows)
    fit_delta=q['gain']-f['gain']
    phase=math.tau*(np.arange(32768)+0.5)/32768
    solar=orbital(phase)
    assert np.isclose(solar.mean(),1.,atol=1e-14)
    h1=2*np.mean(solar*np.cos(phase)); h2=2*np.mean(solar*np.cos(2*phase))
    uniform_snu=69.3*(np.mean(solar[np.cos(phase)>0])-np.mean(solar[np.cos(phase)<0]))
    swap=(1+ECC)/(1-ECC)
    return {'source_URL':URL,'raw_sha256':SHA,'source_txt':source_text,
            'selection_eccentricity':ECC,'period_days':PERIOD,'reference_phase_day':T_PERI,
            'solar_model_window_mean_cpd_per_100t':[RATE,1.27],
            'normalized_first_harmonic':h1,'normalized_second_harmonic':h2,
            'source_window_first_harmonic_cpd_per_100t':RATE*h1,
            'source_window_first_harmonic_norm_unc':1.27*h1,
            'source_window_second_harmonic_cpd_per_100t':RATE*h2,
            'source_only_peak_to_peak_over_annual_mean':orbital(0.)-orbital(math.pi),
            'full_fit_30d_box':all_data,'early_fit':f,'late_fit':q,
            'segment_gain_late_minus_early':fit_delta,
            'segment_gain_difference_conditional_stat_sigma':math.hypot(f['gain_stat_sigma'],q['gain_stat_sigma']),
            'full_fit_center_only':estimate(rows,False),
            'published_borexino_free_fit_rate_period_phase':[[.94,.16],[363.1,3.6],[30.,20.]],
            'published_gallium_real_exposures_WminusS_snu':[-7.6,8.4],
            'published_gallium_expected_WminusS_real_exposures_snu':2.3,
            'gallium_residual_snu':-7.6-2.3,'gallium_residual_unit_published_width':(-7.6-2.3)/8.4,
            'ideal_uniform_semiyear_gallium_WminusS_snu':uniform_snu,
            'suggested_two_position_flux_ratio':swap**2,
            'suggested_position_swap_double_ratio':swap**4,
            'apsidal_retarded_time_difference_s':2*ECC*149597870700/299792458}


def rounded(v):
    if isinstance(v,dict):
        return {k:rounded(x) for k,x in v.items()}
    if isinstance(v,list):
        return [rounded(x) for x in v]
    return float(format(v,'.9g')) if isinstance(v,(float,np.floating)) else v


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--download',action='store_true',help='fetch the fixed collaboration text')
    parser.add_argument('--check',action='store_true',help='offline verification with exact source hash')
    args=parser.parse_args()
    if args.download:
        with urllib.request.urlopen(URL,timeout=30) as stream:
            raw=stream.read()
    else:
        raw=json.loads(OUT.read_text(encoding='utf-8'))['source_txt'].encode('ascii')
    data=rounded(calc(raw))
    if args.check:
        if data!=json.loads(OUT.read_text(encoding='utf-8')):
            raise SystemExit('3731 seasonal numerical mismatch')
        print('3731 seasonal check OK')
    else:
        OUT.write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
