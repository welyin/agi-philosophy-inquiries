"""A finite gauge-ticket and spin-exchange process, including all five seas."""
import argparse
from itertools import combinations
import json
from math import pi,sin,sqrt
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def occupied(n,q,k,count):
    m=np.arange(n)
    p=2*pi*(m-q*k/12)/n
    energy=-2*np.cos(p)
    order=np.argsort(energy)
    assert energy[order[count]]-energy[order[count-1]]>1e-8
    indices=sorted(order[:count])
    return np.exp(1j*np.outer(np.arange(n),p[indices]))/sqrt(n),sum(energy[indices]),int(sum(indices)%n)


def slater(amplitudes):
    n,count=amplitudes.shape
    return {sum(1<<x for x in occ):np.linalg.det(amplitudes[list(occ),:])
            for occ in combinations(range(n),count)}


def added_at(site,initial,final):
    bit=1<<site
    return sum(final[mask|bit].conjugate()*amplitude*(-1)**((mask&(bit-1)).bit_count())
               for mask,amplitude in initial.items() if not mask&bit)


def bond_energies(u,q,k):
    n=len(u)
    rho=u@u.conjugate().T
    weights=np.ones(n,complex)
    weights[-1]=np.exp(2j*pi*q*k/12)
    return np.array([-2*(weights[x]*rho[x,(x+1)%n]).real for x in range(n)])


def local_gate():
    ident=np.eye(2)
    spin=[np.array([[0,1],[1,0]])/2,np.array([[0,-1j],[1j,0]])/2,np.diag([1,-1])/2]
    D=sum(np.kron(np.kron(a,ident)-np.kron(ident,a),a) for a in spin)
    singlet=np.array([0,1,-1,0])/sqrt(2)
    initial=np.kron(singlet,ident)
    vals,base=np.linalg.eigh(D)
    U=(base*np.exp(-1j*pi*vals/sqrt(3)))@base.T.conj()
    assert np.allclose(initial@U@initial.T.conj(),0)
    assert np.allclose(U@initial.T,-2j/sqrt(3)*D@initial.T)


def complete_weak_norm(n,site,k,q,u):
    modes=np.exp(2j*pi*np.outer(np.arange(n),np.arange(n)-q*k/12)/n)/sqrt(n)
    site_mode=np.eye(n)[:,site]
    addition=np.column_stack((site_mode,u))
    p_plus=sum(abs(np.linalg.det(modes[:,idx].conj().T@addition))**2
               for idx in combinations(range(n),3))
    p_minus=sum(abs(np.linalg.det(u.conj().T@np.column_stack((site_mode,modes[:,idx]))))**2
                for idx in range(n))
    return float(p_plus*p_minus)


def filter_budget(c,gap,other_weight):
    bins=c['energy_filter_bins']
    period=c['energy_filter_period_in_J']
    assert period>40+gap
    eigenstate_leak=1/(bins*sin(pi*gap/period))**2
    return {'gap_above_target_within_R1_total_singlet_in_J':round(float(gap),10),
            'bins':bins,'max_controlled_time_in_hbar_over_J':round(2*pi*(bins-1)/period,8),
            'false_accept_bound_single_excited_eigenstate':round(eigenstate_leak,12),
            'false_accept_bound_unconditional_site0':round(eigenstate_leak*other_weight,12)}


def run(c):
    local_gate()
    n=c['sites']
    ncol=c['colors']['occupation_each']
    copies=c['colors']['copies']
    qi,qw=c['colors']['charge'],c['weak']['charge']
    assert c['transfer_link_start']==n-1
    ki=c['initial_flux']
    kf=(ki+c['forward_link_steps'])%12
    col_i,eci,pci=occupied(n,qi,ki,ncol)
    col_f,ecf,pcf=occupied(n,qi,kf,ncol)
    weak_i,ewi,pwi=occupied(n,qw,ki,2)
    weak3,e3,p3=occupied(n,qw,kf,3)
    weak1,e1,p1=occupied(n,qw,kf,1)
    colors=np.linalg.det(col_f.conj().T@col_i)**copies
    before=copies*eci+2*ewi
    after=copies*ecf+e3+e1
    delta=c['reference_triplet_gap_over_J']
    p_single=2*(2/n)*(1-2/n)
    col_ef=copies*sum(bond_energies(col_i,qi,kf))
    weak_bonds=2*bond_energies(weak_i,qw,kf)
    states_i,states_3,states_1=map(slater,(weak_i,weak3,weak1))
    outcomes=[]
    spin_amplitudes=[]
    for j,ej in enumerate(np.eye(n)):
        plus=np.linalg.det(weak3.conj().T@np.column_stack((ej,weak_i)))
        minus=np.linalg.det(weak_i.conj().T@np.column_stack((ej,weak1))).conjugate()
        exact_fock=added_at(j,states_i,states_3)*added_at(j,states_1,states_i).conjugate()
        assert abs(plus*minus-exact_fock)<1e-12
        spin_amplitudes.append(plus*minus)
        probability=2*abs(colors*plus*minus)**2
        assert abs(2*complete_weak_norm(n,j,kf,qw,weak_i)-p_single)<1e-12
        final_weak=sum(weak_bonds)-weak_bonds[(j-1)%n]-weak_bonds[j]
        work=col_ef+final_weak+delta*p_single-before
        outcomes.append({'spin_site':j,'P_complete_target':round(float(probability),12),
                         'P_target_given_R1':round(float(probability/p_single),12),
                         'P_other_R1_states':round(float(p_single-probability),12),
                         'net_energy_into_ring_and_reference_in_J':round(float(work),10)})
    assert abs(sum(spin_amplitudes))<1e-12
    assert all(0<row['P_complete_target']<p_single for row in outcomes)
    assert abs(sum(bond_energies(weak_i,qw,ki))-ewi)<1e-11
    shell_singlets=0
    shell_triplets=0
    # Four spin-orbitals in the twofold second orbital shell, two occupants.
    # Count the multiplicities by subtracting adjacent Sz-sector dimensions.
    for orbitals in combinations([(-1,-1),(-1,1),(1,-1),(1,1)],2):
        msum=sum(spin for _,spin in orbitals)
        shell_singlets+=int(msum==0)-int(msum==2)
        shell_triplets+=int(msum==2)
    assert (shell_singlets,shell_triplets)==(3,1)
    gap=min(np.diff(sorted(-2*np.cos(2*pi*(np.arange(n)-q*kf/12)/n)))[m-1]
            for q,m in ((qi,2),(qw,3),(qw,1)))
    trial=outcomes[0]
    return {'k_visits':[ki,(ki+1)%12,kf],'P_each_ticket_works_ideal':1,
            'P_R1_all_sites':p_single,'P_R0_all_sites':1-p_single,
            'three_color_ground_overlap_probability':round(float(abs(colors)**2),12),
            'initial_bare_matter_energy_in_J':round(float(before),10),
            'bare_final_target_minus_initial_including_reference_in_J':round(float(after-before+delta),10),
            'total_translation_labels_mod_8':[(copies*pci+2*pwi)%n,(copies*pcf+p3+p1)%n],
            'shell_R0_spin_singlet_multiplicity_k4':shell_singlets,'shell_R1_spin_triplet_multiplicity_k4':shell_triplets,
            'outcomes':outcomes,
            'uniform_carrier_joint_site0_and_target':round(trial['P_complete_target']/n,12),
            'finite_readout':filter_budget(c,gap,trial['P_other_R1_states']),
            'uniform_carrier_postselected_uniform_target_amplitude':0,
            'uniform_carrier_traced_out_target_probability':round(float(np.mean([o['P_complete_target'] for o in outcomes])),12)}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    result=run(json.loads((HERE/'inputs.json').read_text(encoding='utf-8')))
    file=HERE/'results.json'
    if args.check:
        assert json.loads(file.read_text(encoding='utf-8'))==result
        print('3171 OK')
    else:
        file.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
