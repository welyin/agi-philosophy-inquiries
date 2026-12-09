"""Rank-breaking flavor corrections preserving the published heavy column."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def weak_invariant(hd):
    # Any three different up eigenvalues give the same down-sector test
    # after division by their Vandermonde product.
    eigen = np.array([0.01, 0.21, 1.])
    hu = np.diag(eigen)
    delta = np.prod([eigen[j]-eigen[i] for i in range(3) for j in range(i+1,3)])
    comm = hu @ hd - hd @ hu
    return np.trace(comm @ comm @ comm).imag / (6*delta)


def run():
    # Last column of table 7 predictions; impose exact column normalization.
    a,b = .00333,.04088
    c = math.sqrt(1-a*a-b*b)
    bottom = np.array([a,b,c])
    e = np.array([b,-a,0]) / math.hypot(a,b)
    f = np.cross(bottom,e)
    gram = np.column_stack([e,f,bottom])
    assert np.allclose(gram.T@gram,np.eye(3))
    ratio = a/b
    ff, ff_spread = .68,.07
    mass_ratio, mass_spread = 53.94,.12
    s_mass = 1/mass_ratio
    d_mass = s_mass*4.675/92.47
    y0 = np.column_stack([0*bottom,0*bottom,bottom])
    cp_max = a*b*c/2
    assert abs(weak_invariant(y0@y0.T)) < 1e-16
    tests=[]
    for theta,phase in [(math.pi/4,0),(math.pi/4,math.pi/2),(math.pi/4,-math.pi/2),(.18,.48)]:
        s = math.cos(theta)*e + np.exp(1j*phase)*math.sin(theta)*f
        d = -np.exp(-1j*phase)*math.sin(theta)*e + math.cos(theta)*f
        v = np.column_stack([d,s,bottom])
        assert np.allclose(v.conj().T@v,np.eye(3))
        quartet = (v[0,1]*v[1,2]*np.conj(v[0,2]*v[1,1])).imag
        formula = -cp_max*math.sin(2*theta)*math.sin(phase)
        assert abs(quartet-formula)<1e-15
        y = np.column_stack([0*bottom,s_mass*s,bottom])
        y_full = np.column_stack([d_mass*d,s_mass*s,bottom])
        assert np.linalg.matrix_rank(y-y0)==1 and np.linalg.matrix_rank(y_full-y0)==2
        assert np.allclose(np.linalg.svd(y,compute_uv=False),[1,s_mass,0])
        assert np.allclose(np.linalg.svd(y_full,compute_uv=False),[1,s_mass,d_mass])
        invariant = weak_invariant(y@y.conj().T)
        assert abs(abs(invariant) - abs(quartet)*s_mass**2*(1-s_mass**2))<1e-14
        tests.append({'theta':round(theta,8),'delta':round(phase,8),
                      'quartet':round(float(quartet),12),'abs_normalized_CP':round(abs(float(invariant)),14)})
    return {'Vtb_unitary_from_other_two':round(c,10),'Vub_over_Vcb':round(ratio,8),
            'restricted_semileptonic_rate_ratio':round(ratio**2/ff,8),
            'vary_FF_only':[round(ratio**2/x,8) for x in (ff+ff_spread,ff-ff_spread)],
            'LHCb_restricted_ratio':.0100,'LHCb_stat_sys':[.0004,.0008],
            'rank_one_to_target_min_operator_norm_in_mb':round(s_mass,10),
            'vary_mb_over_ms_only':[round(1/(mass_ratio+x),10) for x in (mass_spread,-mass_spread)],
            'required_full_rank_Frobenius_in_mb':round(math.hypot(s_mass,d_mass),10),
            'min_second_independent_channel_in_mb':round(d_mass,10),
            'max_abs_J_given_heavy_column':round(cp_max,12),'rank_two_examples':tests}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    result=run()
    file=HERE/'independent_results.json'
    if args.check:
        assert json.loads(file.read_text(encoding='utf-8'))==result
        print('3165 independent OK')
    else:
        file.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
