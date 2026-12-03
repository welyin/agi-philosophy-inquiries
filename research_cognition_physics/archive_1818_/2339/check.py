"""Shared SU(3) edge: matrix functions, exact-design Gram ranks and vacuum return."""
import argparse
import hashlib
import json
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def design():
    root = np.exp(2j*np.pi/3)
    x = np.roll(np.eye(3),1,axis=0)
    z = np.diag(root**np.arange(3))
    fourier = root**np.outer(np.arange(3),np.arange(3))/np.sqrt(3)
    shear = np.diag([1.,1.,root])
    displacements = [np.linalg.matrix_power(x,k)@np.linalg.matrix_power(z,j)
                     for k in range(3) for j in range(3)]
    queue = deque([np.eye(3)])
    representatives = {}
    while queue:
        u = queue.popleft()
        nonzero = u.flat[np.flatnonzero(abs(u)>1e-7)[0]]
        u = u*(nonzero.conjugate()/abs(nonzero))
        key = tuple(np.rint(np.r_[u.real.flatten(),u.imag.flatten()]*1e7).astype(int))
        if key in representatives:
            continue
        representatives[key] = u*np.exp(-1j*np.angle(np.linalg.det(u))/3)
        queue.extend(v@u for v in [x,z,fourier,shear])
    assert len(representatives)==216
    return list(representatives.values()), displacements


def rounded(x):
    a = np.asarray(x,dtype=float).round(10)
    return np.where(a == 0, 0., a).tolist()


def compare(a,b):
    np.testing.assert_allclose(a,b,atol=1e-12,rtol=1e-12)


def test_orientation(group, roots, forward, angle):
    i9 = np.eye(9)
    swap = i9.reshape(3,3,9).swapaxes(0,1).reshape(9,9)
    if forward:
        names, dims, energy = ['6','bar3'],[6,3],np.array([2.5,1.])
    else:
        names, dims, energy = ['1','8'],[1,8],np.array([0.,2.25])
    phase = np.exp(-1j*angle*energy)
    rows, expectations = [], np.zeros(2)
    avg = np.zeros((9,9),complex)
    for g in group:
        w = np.kron(g,g if forward else g.conj().T)
        blocks = [w@(i9+swap)/2,w@(i9-swap)/2] if forward else [swap/3, w-swap/3]
        compare(sum(blocks),w)
        rows.append(w.ravel())
        for j, block in enumerate(blocks):
            expectations[j] += (np.linalg.norm(block,'fro')**2 / 9)/len(group)
        avg += w.conj().T@(phase[0]*blocks[0]+phase[1]*blocks[1])/len(group)
    rows = np.array(rows)
    gram = rows.conj().T@rows/(9*len(group))
    eigenvalues = np.linalg.eigvalsh(gram)
    theory = np.sort([0.]*(81-sum(d*d for d in dims))+
                     [1/(9*d) for d in dims for _ in range(d*d)])
    compare(eigenvalues,theory)
    weight = np.array(dims)/9
    compare(expectations,weight)
    # Each root has an exclusive incoming edge. Its independent Haar twirl is a
    # first moment, exactly reproduced by these nine Weyl conjugations.
    k = np.zeros((9,9),complex)
    for a in roots:
        for b in roots:
            transform = np.kron(a,b)
            k += transform.conj().T@avg@transform/len(roots)**2
    phi = weight@phase
    compare(k,phi*i9)
    mean = weight@energy
    return dict(orientation='same' if forward else 'opposite',irreps=names,
                weights=rounded(weight),energy_in_fundamental_units=rounded(energy),
                shared_link_reduced_rank=int(np.count_nonzero(eigenvalues>1e-10)),
                mean_variance_third_centered_moment=rounded([mean, weight@(energy-mean)**2,
                                                             weight@(energy-mean)**3]),
                vacuum_amplitude_real_imag=rounded([phi.real,phi.imag]),
                all_edges_vacuum_probability=rounded(abs(phi)**2),
                perfect_sector_record_kept_vacuum_probability=rounded(weight@weight),
                largest_partner_operator_error_in_quadrature=rounded(np.linalg.norm(k-phi*i9,2)))


def main():
    c=json.loads((HERE/'inputs.json').read_bytes())
    old=json.loads((HERE/c['old_single_edge']).read_bytes())
    four=json.loads((HERE/c['old_four_deliveries']).read_bytes())
    old_size=sum(old['colour']['one_edge_colour_dimensions_vacuum_once_twice'])
    assert old_size==55 and four['step_edge_active_dimensions_for_all_inputs'][3]==165
    group, roots=design()
    phase=c['exposure_angle_in_pi']*np.pi*c['relative_change_in_fundamental_energy']
    outcomes=[test_orientation(group,roots,yes,phase) for yes in (True,False)]
    different=outcomes[1]['all_edges_vacuum_probability']
    assert abs(different-49/81) <= 5.1e-11  # the stored probability has ten decimals
    n=c['edges_only_in_one_loop']
    q=c['fundamental_energy_in_work_quanta']
    return dict(round=2339, old_two_forward_link_registry=old_size,
                only_new_shared_block_above_old_registry=64, shared_registry_dimension=119,
                four_forward_third_prefix_dimension=165,
                all_distinct_other_link_labels_uniform_upper=83,
                ready_work_capacity_in_quarter_fundamental_units=c['shared_edge_work_capacity']+
                    n*c['each_other_edge_work_capacity'],
                maximum_prepared_all_link_energy_in_work_units=q*n+10,
                resources_exclude_clock_and_cargo_transport=True,
                outcomes=outcomes, signed_difference_of_third_centered_moments=0.625,
                signed_echo_probability_difference=rounded(1-different),
                common_source_full_energy_shell_without_local_exposure_probability=1,
                squared_return_when_no_midcourse_projection=True,
                retrieved_old_partner_given_all_vacuum=1)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    data=(json.dumps(main(),indent=2,allow_nan=False)+'\n').encode()
    out=HERE/'results.json'
    if args.check:
        assert data==out.read_bytes()
    else:
        with out.open('xb') as f:
            f.write(data)
    print('2339',hashlib.sha256(data).hexdigest()[:12])
