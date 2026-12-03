"""Two ordered material emissions from a returned ancestor; physical Fock readout."""
import argparse
import hashlib
import json
import math
import runpy
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
I = np.eye(2)
X = np.array([[0., 1.], [1., 0.]])
Y = np.array([[0., -1j], [1j, 0.]])


def birth():
    # The two fresh readout registers coherently copy the right ready-slot result.
    u = (np.eye(4)-1j*np.kron(Y,X))/math.sqrt(2)
    branches = [u.reshape(2,2,2,2)[:,b,:,0] for b in (0,1)]
    pair = np.zeros((2,2,2,2),complex)  # left-out, right-out, joint cat word, left-in
    for b,k in enumerate(branches):
        ready = np.zeros((2,2,2),complex)
        ready[:,b,:] = k
        recovered = (u@u if b else np.eye(4))@ready.reshape(4,2)
        pair[:,:,b,:] = (-1)**b*recovered.reshape(2,2,2)
    target = np.zeros_like(pair)
    target[:,0,0,:] = target[:,0,1,:] = I/math.sqrt(2)
    assert np.linalg.norm(pair-target)<1e-13
    return np.linalg.norm(pair-target)


def beam_matrix(count, phase):
    """Symmetric power of the balanced single-mode transfer acting on |n-j,j>."""
    h = np.array([[1, np.exp(-1j*phase)], [1, -np.exp(-1j*phase)]])/math.sqrt(2)
    out = np.zeros((count+1,count+1),complex)
    for j in range(count+1):
        for a in range(count-j+1):
            for b in range(j+1):
                i = a+b
                scale = math.sqrt(math.factorial(i)*math.factorial(count-i) /
                                  (math.factorial(j)*math.factorial(count-j)))
                out[i,j] += (scale * math.comb(count-j,a)*math.comb(j,b) *
                             h[0,0]**(count-j-a)*h[1,0]**a*h[0,1]**(j-b)*h[1,1]**b)
    np.testing.assert_allclose(out.conj().T@out,np.eye(count+1),atol=3e-14)
    return out


def material_readhead(phase_d,phase_k):
    transfer = np.kron(beam_matrix(1,phase_d),beam_matrix(3,phase_k))
    parity = np.diag([(-1)**(i+j) for i in range(2) for j in range(4)])
    measured = transfer.conj().T@parity@transfer
    # DK = D in first, all three KG in second; KD is the reverse order.
    selected=[3,4]
    projected=measured[np.ix_(selected,selected)]
    theta=phase_d-3*phase_k
    expected=np.array([[0,np.exp(-1j*theta)],[np.exp(1j*theta),0]])
    np.testing.assert_allclose(projected,expected,atol=3e-14)
    return projected


def readhead(theta):
    # Same phase per particle; the reversed occupancies 1 and 3 leave a difference of 2.
    return material_readhead(-theta/2,-theta/2)


def source_orders():
    # Only the third source in each loaded triple needs control. 0,1 denote bright,dark.
    # The ready catalogue maps bright to H and dark to L with the same -i amplitude.
    state=np.zeros((2,2,2,2),complex)  # two source pages, two emitted labels
    state[0,0,0,0]=state[1,1,0,0]=1/math.sqrt(2)
    after=np.zeros_like(state)
    for r,s,i,j in np.ndindex(state.shape):
        after[r,s,i^r,j^(1-r)] -= state[r,s,i,j]  # (-i)^2
    neutral_basis=[np.array([1.,1.])/math.sqrt(2),np.array([1.,-1.])/math.sqrt(2)]
    probabilities=[]
    for u,e in enumerate(neutral_basis):
        for v,f in enumerate(neutral_basis):
            projection=np.einsum('r,s,rsij->ij',e,f,after)
            prob=float(np.vdot(projection,projection).real)
            probabilities.append(prob)
            assert abs(2*projection[0,1]*projection[1,0].conjugate()/prob-(-1)**(u+v))<1e-13
    return probabilities


def chsh(visibility, angles_a, angles_b, h):
    rho=np.zeros((4,4),complex)
    rho[0,0]=rho[3,3]=0.5
    rho[0,3]=h*visibility/2
    rho[3,0]=rho[0,3].conjugate()
    corr=[[float(h*np.trace(rho@np.kron(readhead(a),readhead(b))).real)
           for b in angles_b] for a in angles_a]
    return corr,corr[0][0]+corr[0][1]+corr[1][0]-corr[1][1]


def evaluate():
    cfg=json.loads((HERE/'inputs.json').read_bytes())
    birth()
    old=runpy.run_path(str(HERE/cfg['native_converter']))
    table=old['catalogue']()
    native=old['physical_inputs']()
    s1,s2=[table[tuple(map(int,w))] for w in cfg['words']]
    assert s1==('Dirac',(3,0,0),0) and s2==('KG',(3,0,0),0)
    one_cell_bright = max(float(m[1,1,1].real) for m in native)
    selected=max(native,key=lambda m:m[1,1,1].real)
    np.testing.assert_allclose(selected[1,1:,1:]/one_cell_bright,[[1.,0.],[0.,0.]],atol=1e-13)
    p = one_cell_bright**3/2
    assert abs(p-4/729)<1e-12
    energy=3*math.sqrt(2)
    d=np.outer([energy,3,0,0],[energy,3,0,0])/energy
    k=np.outer([math.sqrt(2),1,0,0],[math.sqrt(2),1,0,0])/math.sqrt(2)
    assert np.linalg.norm(d-3*k)<1e-12
    outcome=source_orders()
    shared_phases=np.exp(2j*np.pi*np.arange(8)/8)
    assert abs(np.mean(shared_phases))<1e-14
    joint_shared=float(np.mean(shared_phases*shared_phases.conj()).real)
    joint_independent=float(np.mean(np.outer(shared_phases,shared_phases.conj())).real)
    for geometric_shift in [0.,.83,-1.7,math.pi]:
        np.testing.assert_allclose(material_readhead(3*geometric_shift,geometric_shift),X,atol=2e-14)
    angles_a = np.pi*np.array(cfg['settings_a_in_pi'])
    angles_b = np.pi*np.array(cfg['settings_b_in_pi'])
    corr,S=chsh(1.,angles_a,angles_b,1)
    assert np.allclose(corr,chsh(1.,angles_a,angles_b,-1)[0])
    assert abs(S-2*math.sqrt(2))<1e-12
    _,dephased=chsh(0.,angles_a,angles_b,1)
    vis=cfg['phase_aligned_joint_real_visibility_floor']
    _,s_min=chsh(vis,angles_a,angles_b,1)
    lo=.5+s_min/8-cfg['arbitrary_change_in_game_win_probability_budget']
    threshold=(.75+lo)/2
    trials=math.ceil(math.log(1/cfg['false_decision_cap_each'])/(2*(threshold-.75)**2))
    cap=cfg['bank_attempt_cap_per_triple']
    def tidy(x):
        if isinstance(x,dict):
            return {k:tidy(v) for k,v in x.items()}
        if isinstance(x,list):
            return [tidy(v) for v in x]
        if isinstance(x,float):
            return 0. if abs(x)<1e-12 else float(f'{x:.11g}')
        return x
    return tidy({'catalogue_words_and_outputs':dict(zip(cfg['words'],[s1,s2])),
        'local_packet_energy':energy,'local_packet_absolute_momentum':3,
        'two_bin_total_energy':4*energy,
        'local_one_sided_T00_T0x_Txx':[d[0,0],d[0,1],d[1,1]],
        'old_three_six_and_bright_probability_per_offered_batch':p,
        'two_source_batches_simultaneously_ready_probability_independent':p*p,
        'two_separate_caps_probability_both_ready':(1-(1-p)**cap)**2,
        'mean_original_triples_to_load_two_with_storage':2/p,
        'four_neutral_X_signed_outcome_probabilities':outcome,
        'joint_visibility_uniform_single_phases_shared_or_independent':[joint_shared,joint_independent],
        'common_spacetime_shift_only_CHSH':2.,
        'source_order_probability_for_one_heavy_packet_each_end':{
            'independent_equal_emissions_then_selection':.5,
            'one_returned_seed_complementary_orders':1.},
        'CHSH_four_expected_correlations_after_h_correction':corr,
        'ideal_S':S,'classical_record_counterpart_S_with_same_settings':dephased,
        'joint_visibility_threshold_ideal_equatorial':1/math.sqrt(2),
        'independent_single_emission_overlap_threshold':2**(-.25),
        'CHSH_null_game_win_ceiling':.75,'candidate_win_probability_after_budget':lo,
        'predeclared_win_fraction_threshold':threshold,
        'heralded_games_for_each_error_bound':trials})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    output=json.dumps(evaluate(),indent=2,ensure_ascii=False)+'\n'
    path=HERE/'results.json'
    if args.check:
        assert json.loads(path.read_bytes())==json.loads(output)
    else:
        path.write_text(output,encoding='utf-8')
    print('1900',hashlib.sha256(output.encode()).hexdigest()[:12])
