"""Common mass shell, finite mode-mismatch floor and a reversible loaded shear."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import runpy
import numpy as np

HERE=Path(__file__).resolve().parent


def momenta(r2):
    if r2<0:
        return []
    m=math.isqrt(r2)
    return [(i,j,k) for i,j,k in itertools.product(range(-m,m+1),repeat=3)
            if i*i+j*j+k*k==r2]


def evolve(matrix,t):
    w,u=np.linalg.eigh(matrix)
    return (u*np.exp(-1j*t*w))@u.conj().T


def run():
    cfg=json.loads((HERE/'inputs.json').read_bytes())
    arch=runpy.run_path(str(HERE/cfg['native_converter']))
    table=arch['catalogue']()
    actual=[table[tuple(map(int,w))] for w in cfg['low_words']]
    assert actual==[('Dirac',(3,0,0),0),('KG',(3,0,0),0)]
    q_bright=max(float(v[1,1,1].real) for v in arch['physical_inputs']())
    assert abs(q_bright-2/9)<1e-13
    kappa=2*math.sqrt(2)
    catalogue=[]
    for n in range(1,31):
        if 2*n*n%9==0 and momenta(2*n*n//9-1):
            catalogue.append(n)
    assert catalogue==list(range(3,31,6))
    shell17=momenta(17)
    orbits={}
    for q in shell17:
        name=','.join(map(str,sorted(map(abs,q))))
        orbits[name]=orbits.get(name,0)+1
    # Every three-light-particle half within one energy unit of E5 has each q²<=35.
    n5=5*math.sqrt(2)
    bound=math.floor((n5+1-2)**2-1)
    found=[r for r in range(bound+1) if momenta(r)]
    candidates=[(abs(sum(math.sqrt(1+r) for r in ns)-n5),ns)
                for ns in itertools.combinations_with_replacement(found,3)]
    near_exact=[ns for d,ns in candidates if d<1e-11]
    assert near_exact==[(1,1,17)]
    next_gap,next_shell=min((d,ns) for d,ns in candidates if d>1e-11)
    pulse_error=cfg['maximum_energy_difference_in_individual_N5_half_readout']
    # An integer enclosure certifies the finite exclusion without relying on float cancellation.
    den=10**12
    root_floor=lambda n:math.isqrt(n*den*den)
    target_lo=5*root_floor(2)
    target_hi=target_lo+5
    nonzero_gap=[]
    for _,ns in candidates:
        if ns==(1,1,17):
            continue
        lo=sum(root_floor(1+r) for r in ns)
        nonzero_gap.append(max(0,lo-target_hi,target_lo-(lo+3)))
    certified=min(nonzero_gap)/den
    assert 2*pulse_error<certified<=next_gap
    max_p2=max(sum(x*x for x in (np.array(q)+p+v))
               for q in shell17 for p in np.array(momenta(1)) for v in np.array(momenta(1)))
    assert max_p2==37 and len(momenta(41))>0
    D=6*(math.sqrt(2)-1)
    g=D*math.sqrt(5/32)
    T=4*math.pi/D
    shears=[0.,1/math.sqrt(8),1.]
    material=[]
    donor=[]
    for s in shears:
        reciprocal=np.eye(3)
        reciprocal[1,0]=4*s
        marked=np.linalg.inv(reciprocal).T
        assert abs(np.linalg.det(marked)-1)<1e-12
        q=reciprocal@np.array([1.,0.,0.])
        ekg=6*math.sqrt(1+q@q)
        edir=2*math.sqrt(9+(3*q)@(3*q))
        assert abs(ekg-edir)<1e-12
        material.append(ekg)
        donor.append(6*kappa*(1-s))
    diagonal=np.array(material)+donor-9*kappa
    np.testing.assert_allclose(diagonal,[0,-D,0],atol=1e-14)
    link=g*(np.eye(3,k=1)+np.eye(3,k=-1))
    h=np.diag(diagonal)+link
    prop=evolve(h,T)
    np.testing.assert_allclose(prop[:,0],[0,0,-1],atol=2e-13)
    np.testing.assert_allclose(prop[:,2],[-1,0,0],atol=2e-13)
    np.testing.assert_allclose(prop.conj().T@h@prop,h,atol=2e-13)
    competitor=h.copy()
    competitor[1,1]+=D
    worse=abs(evolve(competitor,T)[2,0])**2
    assert abs(worse-((1-math.cos(math.sqrt(5)*math.pi))/2)**2)<1e-13
    err=cfg['integrated_generator_error']
    eff=cfg['qualified_high_mode_efficiency_floor']
    # Full source-sector operator error; missing outcomes never discarded.
    true_rate=(1-err**2)*eff
    alt_rate=(math.sqrt(worse)+err)**2+cfg['false_high_mode_report_cap']
    ready=q_bright**9/2
    gap=math.sqrt(41)-math.sqrt(37)
    def clean(x):
        if isinstance(x,dict):
            return {k:clean(v) for k,v in x.items()}
        if isinstance(x,(list,tuple,np.ndarray)):
            return [clean(v) for v in x]
        if isinstance(x,(float,np.floating)):
            return 0. if abs(x)<1e-11 else float(f'{x:.11g}')
        if isinstance(x,np.integer):
            return int(x)
        return x
    return clean({'common_N_through_30':catalogue,'shell17_signed_multiplicities':orbits,
        'N5_half_energy_exact_radii_squared':near_exact,'N5_next_energy_gap_and_squared_radii':[next_gap,next_shell],
        'N5_certified_next_gap_lower':certified,'N5_max_light_p_squared':max_p2,'N5_min_invariant_light_mass':math.sqrt(50-max_p2),
        'N5_lower_gap_in_half_momentum':gap,'N5_interval_separation_after_two_errors':gap-2*cfg['maximum_error_in_individual_half_momentum_norm'],
        'shape_coordinates':shears,'field_pair_energies_in_EKG':material,'donor_energies_in_EKG':donor,
        'initial_final_common_energy':9*kappa,'six_donor_work':6*kappa,'middle_total_drop':D,
        'common_adjacent_matrix_element':g,'run_time_in_hbar_per_EKG':T,
        'ideal_conditional_end_transfer_both':abs(prop[2,0])**2,'competitor_heavy_transfer':worse,
        'directional_momentum_change_per_end':[0,12,0],
        'qualified_fraction_good_lower_vs_bad_upper':[true_rate,alt_rate],
        'all_nine_common_sign_true_bright_raw_offer_rate':ready,
        'mean_triple_offers_sequential':2/q_bright**3,'mean_single_cell_offers_for_six_separate_donors':6/q_bright})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    conf=parser.parse_args()
    result=run()
    body=json.dumps(result,indent=2)+'\n'
    path=HERE/'results.json'
    if conf.check:
        assert json.loads(path.read_bytes())==result
    else:
        path.write_text(body,encoding='utf-8')
    print('1904',hashlib.sha256(body.encode()).hexdigest()[:12])
