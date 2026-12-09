"""Three-spin exchange stresses, full closed axial propagation and support impulse."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
EDGES = [(0, 1), (1, 2), (2, 0)]
D1 = np.diag([1., -1.])
D2 = np.array([[0., 1.], [1., 0.]])


def permutation(i, j):
    perm = np.zeros((8, 8))
    for state in range(8):
        different = ((state >> i) ^ (state >> j)) & 1
        other = state ^ (different << i) ^ (different << j)
        perm[other, state] = 1.
    return perm


def ring(cfg):
    points = np.array(cfg['ring_vertices_before_centering'])
    points -= points.mean(axis=0)
    bonds = [points[j]-points[i] for i, j in EDGES]
    actions = [np.eye(8)-permutation(i, j) for i, j in EDGES]
    def h(shape):
        return sum(np.exp(1-np.linalg.norm(shape@bond))*act for bond, act in zip(bonds, actions))

    original = h(np.eye(2))
    compression = cfg['global_compression_check']
    np.testing.assert_allclose(h((1-compression)*np.eye(2)), math.exp(compression)*original, atol=1e-13)
    forces = [sum((bond@strain@bond)*act for bond, act in zip(bonds, actions))
              for strain in (D1, D2)]
    eps = 1e-5
    for strain, force in zip((D1,D2), forces):
        pos = math.cosh(eps)*np.eye(2) + math.sinh(eps)*strain
        neg = math.cosh(eps)*np.eye(2) - math.sinh(eps)*strain
        np.testing.assert_allclose(-(h(pos)-h(neg))/(2*eps), force, atol=2e-10)

    # Compute the physical scalar spin chirality independently in all eight states.
    spin = np.array([[[0,1],[1,0]], [[0,-1j],[1j,0]], [[1,0],[0,-1]]])/2
    chirality = np.zeros((8,8), dtype=complex)
    unit = np.eye(3)
    for a in range(3):
        for b in range(3):
            for c in range(3):
                sign = np.cross(unit[a],unit[b])[c]
                chirality += sign*np.kron(spin[c],np.kron(spin[b],spin[a]))
    f1, f2 = forces
    np.testing.assert_allclose((f1@f2-f2@f1)/(2j), 3*math.sqrt(3)*chirality, atol=3e-14)
    one = np.eye(8)[:,[1,2,4]]
    logical = one @ np.column_stack([np.array([1,-1,0])/math.sqrt(2),
                                    np.array([1,1,-2])/math.sqrt(6)])
    np.testing.assert_allclose(logical.T@f1@logical, 1.5*D1, atol=1e-14)
    np.testing.assert_allclose(logical.T@f2@logical, 1.5*D2, atol=1e-14)
    q, hold = cfg['uniform_log_shear_pulse'], cfg['pulse_time']
    sheared = h(np.diag(np.exp([q,-q])))
    doublet = logical.T@sheared@logical
    spectrum, modes = np.linalg.eigh(sheared)
    U = (modes*np.exp(-1j*hold*spectrum))@modes.T
    out = []
    for sign in [1, -1]:
        state = logical@np.array([1,sign*1j])/math.sqrt(2)
        final = U@state
        read = float(np.vdot(final,f2@final).real)
        delta = doublet[0,0]-doublet[1,1]
        np.testing.assert_allclose(read, -1.5*sign*np.sin(delta*hold), atol=1e-13)
        work_on = np.vdot(state, (sheared-original)@state).real
        work_off = np.vdot(final, (original-sheared)@final).real
        assert abs(work_on+work_off)<1e-13
        out.append(dict(input_chirality=float(np.vdot(state,chirality@state).real),
                        transverse_support_force=read, engagement_work=work_on,
                        restoration_work=work_off))
    return dict(doublet_energies_at_finite_shear=list(np.diag(doublet)),
                signed_indexed_gap=delta, undeformed_exchange_energy=3.,
                scalar_compression_gain=math.exp(compression), handedness_holdout=out)


def axial_run(cfg):
    layers = cfg['layers']
    link = np.diff(np.eye(layers),axis=0)
    chain = link.T@link
    energies, modes = np.linalg.eigh(chain)
    z = np.arange(layers)
    rel = z-cfg['source_centre']
    w = cfg['source_half_width']
    packet = np.where(abs(rel)<w,np.cos(np.pi*rel/(2*w))**2,0.)
    packet = packet*np.exp(1j*np.pi*cfg['source_wave_number_in_pi']*rel)
    packet /= np.linalg.norm(packet)
    coef = modes.T@packet
    recv = cfg['receiver_first_last_inclusive']
    window = np.arange(recv[0],recv[1]+1)
    restricted = modes[window,:]
    overlap = restricted.T@restricted
    pair = np.conj(coef)[:,None]*coef[None,:]*overlap
    diff = energies[:,None]-energies[None,:]

    def probability(time):
        state = restricted@(coef*np.exp(-1j*energies*time))
        return float(np.vdot(state,state).real)

    rows = []
    for lo, hi in cfg['integration_windows']:
        width = hi-lo
        kernel = width*np.exp(1j*diff*(hi+lo)/2)*np.sinc(diff*width/(2*np.pi))
        dwell = float(np.sum(pair*kernel).real)
        # Independent direct time quadrature controls phases and observation windows.
        x, weights = np.polynomial.legendre.leggauss(48)
        direct = width/2*sum(wt*probability((hi+lo+width*t)/2) for wt,t in zip(weights,x))
        assert abs(dwell-direct)<3e-13
        rows.append(dict(time=[lo,hi],receiver_integrated_probability=dwell,
                         positive_or_negative_shear_impulse_magnitude=1.5*dwell))
    # Build full one-flip exchange from actual displaced 3D endpoints at the receiver.
    tri = np.array(cfg['ring_vertices_before_centering'])
    tri -= tri.mean(axis=0)
    def constructed_patch(q):
        H = np.zeros((3*layers,3*layers))
        coords = np.zeros((layers,3,3))
        for n in range(layers):
            coords[n,:,:2] = tri@np.diag(np.exp([q,-q])) if n in window else tri
            coords[n,:,2] = n
        def append(n,i,m,j):
            weight = math.exp(1-np.linalg.norm(coords[n,i]-coords[m,j]))
            a,b = 3*n+i,3*m+j
            H[a,a] += weight
            H[b,b] += weight
            H[a,b] -= weight
            H[b,a] -= weight
        for n in range(layers):
            for i,j in EDGES:
                append(n,i,n,j)
            if n+1<layers:
                for i in range(3):
                    append(n,i,n+1,i)
        return H
    full = constructed_patch(0.)
    triH = 3*np.eye(3)-np.ones((3,3))
    np.testing.assert_allclose(full,np.kron(chain,np.eye(3))+np.kron(np.eye(layers),triH),atol=2e-14)
    plus = np.array([1.,-1.,0])/math.sqrt(2)
    minus = np.array([1.,1.,-2.])/math.sqrt(6)
    expected_force = 1.5*np.kron(np.diag(np.isin(z,window).astype(float)),
                                    np.outer(plus,plus)-np.outer(minus,minus))
    h = 1e-5
    np.testing.assert_allclose(-(constructed_patch(h)-constructed_patch(-h))/(2*h),
                               expected_force,atol=4e-10)
    energy = float(3+np.vdot(packet,chain@packet).real)
    return dict(mean_energy_both_states=energy, axis_energy_variance=float(
        np.vdot(chain@packet,chain@packet).real-(energy-3)**2),
        scalar_force_both_states=-energy,
        receiver_probability=[dict(time=t,probability=probability(t)) for t in cfg['read_times']],
        receiver_windows=rows)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=2e-9,abs_tol=5e-12), (a,b)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args=parser.parse_args()
    cfg=json.loads((HERE/'inputs.json').read_text(encoding='utf-8'))
    result=dict(ring=ring(cfg), transport=axial_run(cfg))
    path=HERE/'results.json'
    if args.check:
        compare(result,json.loads(path.read_text(encoding='utf-8')))
        print('3559 OK')
    else:
        path.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n',encoding='utf-8')
