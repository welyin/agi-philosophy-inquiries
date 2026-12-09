"""A mechanical work cycle and minimum quantum noise of the measured two-port drift."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# Frequencies in cycles/ms. Intervals from the paper's bimodal setting, not fit here.
POINT = {'detuning': [-.22,.15], 'anti': [.49,.03], 'gas': [.46,.02]}
MEAN = 27.5
WAVELENGTH_NM = 1064
RADIUS_NM = 5
RECIPROCAL_BUDGET = .01  # Proposed independent tolerance, cycles/ms.


def drift(detuning, anti, gas, recip=0.):
    H = np.array([[-detuning/2+recip+anti,-recip-anti],
                  [-recip+anti,detuning/2+recip-anti]],dtype=complex)
    return 2*np.pi*(-1j*H-gas*np.eye(2)/2)


def propagator(matrix, time):
    center = np.trace(matrix)/2
    reduced = matrix-center*np.eye(2)
    q = np.sqrt(np.trace(reduced@reduced)/2)
    factor = time if abs(q)<1e-12 else np.sinh(q*time)/q
    return np.exp(center*time)*(np.cosh(q*time)*np.eye(2)+factor*reduced)


def compute():
    det,anti,gas=(POINT[key][0] for key in ('detuning','anti','gas'))
    md = drift(det,anti,gas)
    x = 2*math.pi/WAVELENGTH_NM*math.sqrt(2)*RADIUS_NM
    factor=sum((-x*x/4)**j/(math.factorial(j)*math.factorial(j+1)) for j in range(7))
    # An independently prescribed pair of circular paths, not a fit on a free cycle.
    t = np.linspace(0,2*np.pi,4096,endpoint=False)
    checked=[]
    for s in (-1,1):
        q, dq = np.array([np.cos(t),s*np.sin(t)]),np.array([-np.sin(t),s*np.cos(t)])
        cross=np.array([[0.,2*anti/MEAN],[-2*anti/MEAN,0.]])
        loop=float(2*np.pi*factor*np.mean(np.sum((cross@q)*dq,axis=0)))
        assert abs(loop+s*4*np.pi*anti*factor/MEAN)<1e-14
        checked.append(loop)
    herm = md+md.conj().T
    vals,vec=np.linalg.eigh(herm)
    creation=(vec*np.maximum(vals,0))@vec.conj().T
    absorption=(vec*np.maximum(-vals,0))@vec.conj().T
    np.testing.assert_allclose(herm+absorption-creation,0.,atol=2e-14)
    bounds={}
    for duration in (.05,.10,.20):
        S=propagator(md,duration)
        sigma=np.linalg.svd(S,compute_uv=False)[0]
        ga_max=anti+.03
        rate=2*np.pi*(ga_max-(gas-.02)/2)
        delta_M=2*np.pi*(2*.03+.15/2+.02/2+2*RECIPROCAL_BUDGET)
        sigma_lo=max(0.,sigma-duration*delta_M*np.exp(rate*duration))
        # Check numerical examples across the interval as a guard on, not a proof of, the bound.
        observed=[]
        for dd,gg,yy,rr in itertools.product(*[(v-r,v+r) for v,r in POINT.values()],
                                             (-RECIPROCAL_BUDGET,RECIPROCAL_BUDGET)):
            SS=propagator(drift(dd,gg,yy,rr),duration)
            observed.append(np.linalg.svd(SS,compute_uv=False)[0])
        assert min(observed)>=sigma_lo
        bounds[str(duration)]={'nominal_smax':sigma,
          'nominal_vacuum_output_lower':max(0.,sigma*sigma-1),
          'certified_vacuum_output_lower':max(0.,sigma_lo*sigma_lo-1)}
    assert bounds['0.1']['certified_vacuum_output_lower']>0
    return {'paper':'https://doi.org/10.1038/s41567-024-02589-8','inputs_kHz':POINT,
            'assumed_reciprocal_halfwidth_kHz':RECIPROCAL_BUDGET,
            'mean_frequency_kHz_nominal':MEAN,'assigned_radius_nm':RADIUS_NM,
            'nonlinear_multiplier':factor,'optical_work_over_E0_CW_CCW':checked,
            'gas_dissipated_over_E0':2*np.pi*gas/MEAN,
            'optical_work_magnitude_over_gas_interval':
                [2*(anti-.03)*factor/(gas+.02),2*(anti+.03)*factor/(gas-.02)],
            'minimum_markov_vacuum_creation_per_ms':float(max(vals)),
            'finite_duration_in_ms':bounds}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,str):
        assert a==b
    else:
        np.testing.assert_allclose(a,b,atol=2e-12,rtol=1e-10)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    action=p.add_mutually_exclusive_group(required=True)
    action.add_argument('--check',action='store_true')
    action.add_argument('--write',action='store_true')
    o=p.parse_args()
    path=HERE/'independent_results.json'
    results=compute()
    if o.write:
        with path.open('x',encoding='utf8',newline='\n') as f:
            f.write(json.dumps(results,indent=2,allow_nan=False)+'\n')
    else:
        compare(results,json.loads(path.read_bytes()))
        print('3033 independent optical work, CCR and finite-time gain check passed')
