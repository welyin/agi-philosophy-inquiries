"""Spectrally identical smooth torus Hamiltonians, opposite local charges and polarization."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PROFILES = {'early': (.4, .9), 'middle': (.8, 1.6), 'late': (1.4, 1.8)}


def clifford_action(n, j, v):
    # Z strings followed by X or Y, as a signed permutation in a bit basis.
    pos = j//2
    col = np.arange(2**n)
    sign = np.ones_like(col)
    for lower in range(pos):
        sign *= 1 - 2*((col >> lower)&1)
    if j%2:
        sign = 1j*sign*(1-2*((col >> pos)&1))
    out = np.empty_like(v, dtype=complex)
    out[col ^ (1 << pos)] = sign.reshape((-1,)+(1,)*(v.ndim-1))*v
    return out


I = np.eye(32)
G = np.array([clifford_action(5,j,I) for j in range(10)])


def smooth_angle(r, edges):
    a,b = edges
    if r <= a:
        return 0.
    if r >= b:
        return math.pi/2
    u=(r-a)/(b-a)
    left,right = math.exp(-1/u),math.exp(-1/(1-u))
    return (math.pi/2)*left/(left+right)


def hamiltonian(theta, edges):
    wrapped = (np.asarray(theta)+math.pi)%(2*math.pi)-math.pi
    y = 2*np.sin(wrapped/2)
    r = np.linalg.norm(y)
    if r >= edges[1]:
        return r*G[9]
    f=smooth_angle(r,edges)
    return np.cos(f)*np.einsum('a,aij->ij', y,G[:9]) + r*np.sin(f)*G[9]


def wilson(edges, steps):
    # Unit-normalized overlap links of occupied eigenvectors in arbitrary gauges.
    def basis(k):
        phi=2*math.pi*k/steps
        theta=np.zeros(9)
        theta[:2]=2*np.arcsin(.6*np.array([np.cos(phi),np.sin(phi)]))
        return np.linalg.eigh(hamiltonian(theta,edges))[1][:,:16]
    start=basis(0)
    frame=start
    W=np.eye(16)
    for k in range(1,steps+1):
        end=start if k==steps else basis(k)
        left,_,right=np.linalg.svd(end.conj().T@frame)
        W=left@right@W
        frame=end
    angles=np.angle(np.linalg.eigvals(W))
    return float(np.mean(abs(angles))),float(np.ptp(abs(angles)))


def local_charges():
    omega=np.linalg.multi_dot(list(G[:9]))
    product=np.linalg.multi_dot(list(G[:8]))
    occupied=(I-G[8])/2
    area=2*math.pi**4.5/math.gamma(4.5)
    norm=math.factorial(4)*(2*math.pi)**4
    out=[]
    for s in (-1,1):
        sector=(I+s*omega)/2
        p=sector@occupied
        density=(math.factorial(8)/2**8)*np.trace(p@product).real
        ch4=density*area/norm
        assert np.isclose(ch4,-s)
        out.append({'cl9_volume_sign':s,'fiber_rank':int(round(np.trace(p).real)),
                    'ch4':float(ch4),'fourth_chern_class_integral':float(-6*ch4)})
    return out


def finite_range(generators, theta, v):
    out=np.zeros_like(v,dtype=complex)
    for i,angle in enumerate(theta):
        out += math.sin(angle)*clifford_action(generators,2*i,v)
        out += (1-math.cos(angle))*clifford_action(generators,2*i+1,v)
    return out


def run():
    rng=np.random.default_rng(3335)
    conjugation=np.linalg.multi_dot(list(G[[1,3,5,7]]))
    assert np.allclose(conjugation@conjugation.conj(),I)
    cliff=max(np.linalg.norm(a@b+b@a-2*(i==j)*I,ord=np.inf)
              for (i,a),(j,b) in itertools.product(enumerate(G),repeat=2))
    probes=[np.zeros(9),np.full(9,np.pi),np.linspace(-3.,3.,9)]
    probes.extend(rng.normal(size=9)*scale for scale in np.geomspace(.01,3,25))
    probes.extend(np.r_[2*np.arcsin(r/2),np.zeros(8)] for r in np.linspace(.01,1.95,50))
    spec=weyl=periodic=0.
    for theta in probes:
        g=2*np.linalg.norm(np.sin(theta/2))
        for edges in PROFILES.values():
            h=hamiltonian(theta,edges)
            spec=max(spec,float(np.linalg.norm(h@h-g*g*I,ord=np.inf)))
            reverse=hamiltonian(-theta,edges)
            weyl=max(weyl,float(np.linalg.norm(reverse+conjugation@h.conj()@conjugation.T.conj(),ord=np.inf)))
            periodic=max(periodic,float(np.max(abs(h-hamiltonian(theta+2*math.pi*rng.integers(-2,3,9),edges)))))
    assert max(spec,weyl,periodic,cliff) < 2e-12
    theta=np.r_[2*np.arcsin(.6),np.zeros(8)]
    initial_projector=(I-G[0])/2
    readouts={}
    for name,edges in PROFILES.items():
        h=hamiltonian(theta,edges)
        final=(I-h/1.2)/2
        prob=float(np.trace(initial_projector@final).real/16)
        assert np.allclose(initial_projector@final@initial_projector,prob*initial_projector)
        f=smooth_angle(1.2,edges)
        phase=math.pi*(1-math.sin(f))
        coarse,_=wilson(edges,120)
        fine,spread=wilson(edges,240)
        assert abs(fine-phase)<.0001 and abs(prob-(1+math.cos(f))/2)<1e-12
        readouts[name]={'switch_window_g':edges,'switch_angle_at_g_1_2_rad':f,
                        'negative_energy_quench_probability':prob,'absolute_Wilson_phase_exact_rad':phase,
                        'neutral_half_filled_mean_promoted_particles':16*(1-prob),
                        'neutral_half_filled_probability_no_promoted_particles':prob**16,
                        'absolute_Wilson_phase_120_240_links_rad':[coarse,fine],
                        'spread_of_absolute_eigenphases_240_links':spread}
    v=rng.normal(size=512)+1j*rng.normal(size=512)
    v/=np.linalg.norm(v)
    extra=max(float(np.linalg.norm(finite_range(9,t,finite_range(9,t,v))
                                   - 4*np.sum(np.sin(t/2)**2)*v)) for t in probes)
    assert extra<1e-12
    phase=math.pi*(1-1/math.sqrt(2))
    return {'dimension':32,'cl9_sectors':local_charges(), 'neutral_half_filled_counts_16_32':
            [math.comb(16,8),math.comb(32,16)], 'max_cl10_anticommutator_error':cliff,
            'max_h_squared_error':spec,'max_reverse_root_error':weyl,'max_periodicity_error':periodic,
            'radius_g':1.2,'positive_negative_energy_gap':2.4,'profiles':readouts,
            'middle_unpolarized_interferometer_real_trace_per_rank':math.cos(phase),
            'nearest_neighbor_sufficient_example_dimension':512,'nearest_neighbor_h_squared_error':extra}


def rounded(value):
    if isinstance(value, dict):
        return {k:rounded(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)):
        return [rounded(v) for v in value]
    if isinstance(value,float):
        if 0 < abs(value) < 1e-11:
            return float(f'{value:.1e}')
        return round(value,10)
    return value


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    result=rounded(run())
    dest=HERE/'independent_results.json'
    if args.check:
        saved=json.loads(dest.read_text(encoding='utf-8'))
        def equivalent(a,b):
            if isinstance(a,dict):
                return a.keys()==b.keys() and all(equivalent(v,b[k]) for k,v in a.items())
            if isinstance(a,list):
                return len(a)==len(b) and all(equivalent(v,w) for v,w in zip(a,b))
            return math.isclose(a,b,rel_tol=1e-11,abs_tol=2e-12)
        if not equivalent(result,saved):
            raise SystemExit('3335 matrix check differs')
        print('3335 independent spectrum, local charges and polarization verified')
    else:
        dest.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
