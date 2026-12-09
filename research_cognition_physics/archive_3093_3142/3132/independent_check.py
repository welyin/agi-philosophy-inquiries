"""Three-layer graphene: actual Raman readouts and a hidden support test."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent


def candidate(gamma,low,high):
    bonds=np.array([[1.,-1.,0.],[0.,1.,-1.]])
    curv=bonds[0]-bonds[1]
    k=low**2-gamma
    h=(high**2-gamma-3*k)/6
    assert k>=0 and h>=0 and gamma>=0
    return gamma*np.eye(3)+k*bonds.T@bonds+h*np.outer(curv,curv),k,h


def compute():
    measured_low,measured_high=19.,33.
    cold_bilayer,bulk=31.,43.
    examples=[]
    vectors=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
    normalized=vectors/np.linalg.norm(vectors,axis=1)[:,None]
    for gamma in [0.,100.]:
        stiffness,k,h=candidate(gamma,measured_low,measured_high)
        projected=normalized@stiffness@normalized.T
        assert np.allclose(projected,np.diag([gamma,measured_low**2,measured_high**2]))
        # Exact finite-frequency responses of the two relative optical readouts.
        z=11.3+0.7j
        response=normalized@np.linalg.solve(stiffness-z*z*np.eye(3),normalized.T)
        assert np.max(np.abs(response-np.diag(1/(np.diag(projected)-z*z)))) < 1.e-12
        examples.append({'foundation_cm_minus_two':gamma,'bond':k,'bond_difference':h,
                         'uniform_mode_cm_minus_one':math.sqrt(gamma),
                         'relative_resolvents_real_at_11p3_plus_0p7i':
                              [round(float(a.real),10) for a in np.diag(response)[1:]]})
    assert examples[0]['relative_resolvents_real_at_11p3_plus_0p7i']==examples[1]['relative_resolvents_real_at_11p3_plus_0p7i']
    pred=math.sqrt(3)*measured_low
    return {'ABA_high_cm_minus_one_from_ABC_low':round(pred,6),'observed_ABA_high':measured_high,
            'residual_observed_minus_predicted_cm_minus_one':round(measured_high-pred,6),
            'bilayer_based_room_temperature_predictions':{'ABC_low':cold_bilayer/math.sqrt(2),
                        'ABA_high':cold_bilayer*math.sqrt(1.5),'bulk':cold_bilayer*math.sqrt(2),
                        'approx_reported_bulk':bulk},
            'effective_high_temperature_shear_stiffness_ratio_vs_bilayer_by_ABA':
                 round((measured_high/(cold_bilayer*math.sqrt(1.5)))**2,8),
            'two_models_same_relative_spectrum':examples,
            'support_pinned_uniform_co_period_ps':round(1.e12/(10*2.99792458e10),7)}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    result=compute()
    path=ROOT/'independent_results.json'
    if args.check:
        assert json.loads(path.read_text(encoding='utf-8'))==result
        print('3132 independent: real shear peaks and two positive isospectral optical models checked')
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')

