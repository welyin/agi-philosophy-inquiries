"""Physical translations, seam kicks and independent finite-ring energy diagnostics."""
import argparse
from itertools import combinations
import json
from math import pi, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
MULTIPLICITIES = {-2:3, 3:2}


def orbitals(length, charge, k):
    phase = 2*pi*charge*k/12
    shift = np.roll(np.eye(length,dtype=complex),-1,axis=0)
    shift[-1,0] *= np.exp(1j*phase)
    momenta = (2*pi*np.arange(length)+phase)/length
    waves = np.exp(1j*np.outer(np.arange(length),momenta))/sqrt(length)
    assert np.allclose(shift@waves,waves*np.exp(1j*momenta))
    return waves, -2*np.cos(momenta), shift


def sector_levels(length, n, k):
    ground, excited_gaps = 0.,[]
    degeneracy=1
    momentum=0
    for q,flavors in MULTIPLICITIES.items():
        waves, one_body, shift=orbitals(length,q,k)
        options=sorted((float(sum(one_body[list(occ)])),occ)
                       for occ in combinations(range(length),n))
        energy,occ = options[0]
        deg = sum(abs(e-energy)<1e-9 for e,_ in options)
        degeneracy *= deg**flavors
        ground += flavors*energy
        higher = [e-energy for e,_ in options if e-energy>1e-9]
        excited_gaps.append(min(higher))
        filled = waves[:,list(occ)]
        det = np.linalg.det(filled.conj().T @ shift @ filled)
        expected = np.exp(2j*pi*(sum(occ)+q*k*n/12)/length)
        assert abs(det-expected)<1e-10
        momentum+=flavors*sum(occ)
    return ground,ground+min(excited_gaps),degeneracy,momentum%length


def kick(length,n,k,delta):
    target=k+delta
    probability,work,excess=1.,0.,0.
    by_charge={}
    for q,flavors in MULTIPLICITIES.items():
        before,e0,_=orbitals(length,q,k)
        after,e1,shift=orbitals(length,q,target)
        order0=np.argsort(e0)
        order1=np.argsort(e1)
        assert e0[order0[n]]-e0[order0[n-1]]>1e-9
        assert e1[order1[n]]-e1[order1[n-1]]>1e-9
        initial=before[:,order0[:n]]
        ground=after[:,order1[:n]]
        p=float(abs(np.linalg.det(ground.conj().T@initial))**2)
        by_charge[str(q)]=round(p,10)
        probability*=p**flavors
        new_energy=np.trace(initial.conj().T@(-shift-shift.conj().T)@initial).real
        work+=flavors*(new_energy-sum(e0[order0[:n]]))
        excess+=flavors*(new_energy-sum(e1[order1[:n]]))
    return {'single_flavor_probability':by_charge,'all_five_ground_probability':round(probability,10),
            'mean_work_in_J':round(float(work),10),'excess_above_target_ground_in_J':round(float(excess),10)}


def case(length,n):
    levels=[sector_levels(length,n,k) for k in range(12)]
    e=min(row[0] for row in levels)
    low=[k for k,row in enumerate(levels) if abs(row[0]-e)<1e-9]
    assert low==[2,10] and all(levels[k][2]==1 for k in low)
    nearest=min(x for row in levels for x in row[:2] if x-e>1e-9)
    momenta=[levels[k][3] for k in low]
    assert momenta==[n//2,length-n//2]
    delta=2*pi*(momenta[0]-momenta[1])/length
    assert abs(sum(np.exp(1j*delta*np.arange(length))))<1e-10
    return {'length':length,'fermions_per_flavor':n,'lowest_k':low,'translation_labels_mod_L':momenta,
            'gap_to_rest_in_J':round(nearest-e,10),
            'safe_abs_electric_coefficient_per_link_in_J':round((nearest-e)/(4*length),10),
            'individual_link_kicks_from_2':{str(s):kick(length,n,2,s) for s in (-4,-1,1)}}


def run():
    hz_per_pi=1.510 # kHz, measured single-link frequency at zero field
    return {'ring_cases':[case(8,2),case(9,2),case(8,4)],
            'trapped_ion_Z2_nominal_two_state_model':{
                str(r):{'frequency_kHz':round(hz_per_pi*sqrt(1+r*r),7),
                        'max_transfer':round(1/(1+r*r),7)}
                for r in (.02,.79,1.57)}}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    result=run()
    file=HERE/'independent_results.json'
    if args.check:
        assert json.loads(file.read_text(encoding='utf-8'))==result
        print('3167 independent OK')
    else:
        file.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
