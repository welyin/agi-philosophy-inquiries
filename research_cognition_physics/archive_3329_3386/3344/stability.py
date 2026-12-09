"""SU(4) filled-ring curvature in charged directions on a periodic Cartan flux."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
MAG=np.array([1.,-1.,0.,0.]); PHASE=math.pi*np.array([-.25,.75,.25,-.75]); THETA=math.pi/2
ROOTS=list(itertools.combinations(range(4),2))


def ring(edges):
    n=len(edges[0]); h=np.zeros((4*n,4*n),complex)
    for s,e in enumerate(reversed(edges)):
        t=(s+1)%4; a=slice(n*s,n*s+n); b=slice(n*t,n*t+n)
        h[b,a]=-e; h[a,b]=-e.conj().T
    return h


def edge_blocks(root,x,plane,theta):
    def forward(d,xi):
        return np.diag(np.exp(-1j*theta*xi*MAG[list(root)])) if d==1 else np.eye(2)
    d,e=plane
    return [forward(d,x),forward(e,x+(d==0)),forward(d,x+(e==0)),forward(e,x)]


def local_curvature(root,x,plane,theta):
    edges=edge_blocks(root,x,plane,theta)
    def oriented(blocks):return [*blocks[:2],blocks[2].conj().T,blocks[3].conj().T]
    eig,frame=np.linalg.eigh(ring(oriented(edges))); occ=frame[:,:2]; exc=frame[:,2:]
    gaps=eig[2:,None]-eig[None,:2]
    assert np.min(gaps)>1.
    def quadratic(z):
        # Coefficients of epsilon and epsilon^2 in the original microscopic h.
        tangent=[np.array([[0,v],[v.conjugate(),0]],complex) for v in z]
        linear=ring(oriented([1j*a@e for a,e in zip(tangent,edges)]))
        quad=ring(oriented([-.5*a@a@e for a,e in zip(tangent,edges)]))
        mat=exc.conj().T@linear@occ
        return float(np.trace(occ.conj().T@quad@occ).real-np.sum(abs(mat)**2/gaps))
    basis=np.eye(4,dtype=complex); diag=np.array([quadratic(v) for v in basis]); K=np.diag(diag.astype(complex))
    for i,j in itertools.combinations(range(4),2):
        re=(quadratic(basis[i]+basis[j])-diag[i]-diag[j])/2
        im=-(quadratic(basis[i]+1j*basis[j])-diag[i]-diag[j])/2
        K[i,j],K[j,i]=re+1j*im,re-1j*im
    return K


def periodic_matrix(root,ks,local,mass):
    # k_x here is the Bloch phase *per magnetic cell* (4 spatial x links).
    px,py,pz=np.exp(1j*np.array(ks)); syz=[1.,py,pz]
    Q=np.eye(12,dtype=complex)*mass
    for x in range(4):
        for (d,e),K in local[x].items():
            A=np.zeros((4,12),complex)
            for k,(direction,advance) in enumerate([(d,None),(e,d),(d,e),(e,None)]):
                xn=x; phase=1.
                if advance==0: xn=(x+1)%4; phase=px if x==3 else 1.
                elif advance is not None: phase=syz[advance]
                A[k,3*xn+direction]=phase
            Q+=A.conj().T@K@A
    return Q


def evaluate(theta,magnetic_period,bloch=True):
    rows=[]
    for root in ROOTS:
        i,j=root; mass=abs(np.exp(1j*(PHASE[i]-PHASE[j]))-1)**2/8
        planes=[(0,1),(0,2),(1,2)]
        local=[{p:local_curvature(root,x,p,theta) for p in planes} for x in range(magnetic_period)]
        lmin=min(float(np.linalg.eigvalsh(f[(0,1)])[0]) for f in local)
        bound=mass+2*min(lmin,0.)
        slope_difference=abs(math.sin(theta*MAG[i]/4)-math.sin(theta*MAG[j]/4))/2
        row={'colors_1_based':[i+1,j+1],'mixed_plaquette_mass_coefficient':mass,
             'lowest_local_xy_eigenvalue':lmin,'all_momenta_lower_bound':bound,
             'analytic_all_momenta_lower_bound':mass-3*slope_difference}
        if bloch:
            spectra=[]
            for indices in itertools.product(range(2),range(8),range(4)):
                ks=[2*math.pi*n/N for n,N in zip(indices,(2,8,4))]
                Q=periodic_matrix(root,ks,local,mass)
                spectra.append((float(np.linalg.eigvalsh(Q)[0]),indices))
            val=min(v for v,_ in spectra)
            idx=next(ids for v,ids in spectra if v<=val+1e-10)
            assert val>=bound-1e-13
            row.update({'finite_8_8_4_lowest':val,'attaining_indices':list(idx)})
        rows.append(row)
    return rows


def strong_witness():
    # Explicit charge-12 perturbation per four-site x cell, with y phase i**y.
    pattern=np.array([[-1,.5-.5j,0],[0,-.5-.5j,0],
                      [1,-.5+.5j,0],[0,.5+.5j,0]],complex)/2
    root=(0,1)
    local=[{p:local_curvature(root,x,p,THETA)
            for p in [(0,1),(0,2),(1,2)]} for x in range(4)]
    matrix=periodic_matrix(root,(0,math.pi/2,0),local,.5)
    unit=pattern.ravel()
    assert math.isclose(float(np.vdot(unit,unit).real),1.)
    coefficient=float(np.vdot(unit,matrix@unit).real)

    def edge(x,y,d,eps):
        x,y=x%4,y%4
        if d==3:
            return np.diag(np.exp(1j*PHASE[:2]))
        base=edge_blocks(root,x,(d,(d+1)%3),THETA)[0]
        z=1j**y*pattern[x,d]
        if abs(z)==0:
            return base
        generator=np.array([[0,z],[z.conjugate(),0]],complex)/abs(z)
        rotation=math.cos(eps*abs(z))*np.eye(2)+1j*math.sin(eps*abs(z))*generator
        return rotation@base

    def occupied_energy(x,y,d,e,eps):
        edges=[edge(x,y,d,eps),edge(x+(d==0),y+(d==1),e,eps),
               edge(x+(e==0),y+(e==1),d,eps).conj().T,edge(x,y,e,eps).conj().T]
        return float(np.sum(np.linalg.eigvalsh(ring(edges))[:2]))

    faces=list(itertools.product(range(4),range(4),itertools.combinations(range(4),2)))
    values=[]
    for eps in (.04,.02,.01):
        # Six original filled rings per cell. The two spectator colors cancel.
        diff=math.fsum(occupied_energy(x,y,d,e,eps)-occupied_energy(x,y,d,e,0.)
                       for x,y,(d,e) in faces)
        values.append({'amplitude':eps,'energy_change_per_4x4x1':diff,
                       'change_over_amplitude_squared_and_link_norm':diff/(4*eps**2)})
    assert abs(coefficient-(.5-2*math.sin(math.pi/8)))<2e-13
    assert all(v['energy_change_per_4x4x1']<0 for v in values)
    assert abs(values[-1]['change_over_amplitude_squared_and_link_norm']-coefficient)<5e-5
    return {'bloch_phases':[0,math.pi/2,0],'coefficient_at_maximum_mass':coefficient,
            'without_mass':coefficient-.5,'direct_filled_ring_changes':values}


def run():
    main=evaluate(THETA,4); weak=evaluate(math.pi/6,12,False)
    assert main[0]['finite_8_8_4_lowest']<-.26
    assert min(x['all_momenta_lower_bound'] for x in weak)>.01
    assert min(x['analytic_all_momenta_lower_bound'] for x in weak)>.054
    return {'t':1,'I':10000,'H':MAG.tolist(),'V_angles_over_pi':(PHASE/math.pi).tolist(),
            'strong_flux_finite_lattice':[8,8,4], 'weak_flux_example_lattice':[24,8,4],
            'analytic_sufficient_abs_theta_upper_open':4*math.asin(1/6),
            'cartan_physical_flat_real_modes':12,
            'strong_flux_direct_witness':strong_witness(),
            'theta_pi_over_2':main,'theta_pi_over_6':weak}


def close(a,b):
    if isinstance(a,dict): return a.keys()==b.keys() and all(close(v,b[k]) for k,v in a.items())
    if isinstance(a,list): return len(a)==len(b) and all(close(v,w) for v,w in zip(a,b))
    return math.isclose(a,b,abs_tol=5e-9,rel_tol=1e-9)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true');args=parser.parse_args()
    result=run();target=HERE/'stability_results.json'
    if args.check:
        if not close(result,json.loads(target.read_text(encoding='utf-8'))): raise SystemExit('stability data differ')
        print('3344 charged and neutral stability check passed')
    else: target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
