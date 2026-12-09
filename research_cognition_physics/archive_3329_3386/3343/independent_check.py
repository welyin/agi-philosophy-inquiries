"""Physical root oscillators of the three-link plus one site-loop SU(4) sample."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
N,L,T=4,2,1.
SITES=list(itertools.product(range(L),repeat=3))
PLANES=list(itertools.combinations(range(4),2))
ROOTS=list(itertools.combinations(range(N),2))
H=np.array([-1.5,-.5,.5,1.5]); H_MAIN=np.array([2.1,1.1,-.4,-2.8])
UNIT=np.eye(N,dtype=complex)


def advance(site,d):
    return tuple((v+(k==d))%L for k,v in enumerate(site))


def frequencies_and_force(h,b,I):
    c=math.sqrt(T/(8*I)); energy=force=uniform_force=0.; freqs=[]
    local_variances=np.zeros((len(ROOTS),4))
    for sites in SITES:
        increments=[4*math.sin(math.pi*k/L)**2 for k in sites]
        lattice=sum(increments)
        for r,(i,j) in enumerate(ROOTS):
            n=h[i]-h[j]; rho=math.sqrt(lattice+4*math.sin(n*b/2)**2)
            f=-3*c*n*math.sin(n*b)/rho
            energy+=3*c*rho; force+=f; freqs.append(c*rho)
            transversal=1-np.array(increments+[4*math.sin(n*b/2)**2])/rho**2
            local_variances[r]+=transversal/(len(SITES)*4*I*c*rho)
            if sites==(0,0,0): uniform_force+=f
    return {'root_zero_point':energy,'outward_generalized_force':force,
            'uniform_momentum_part_of_force':uniform_force,'min_Omega':min(freqs),'max_Omega':max(freqs),
            'largest_site_transverse_cartesian_width':math.sqrt(np.max(local_variances))}


def real_space_modes(theta):
    # Position-space curl of all six real plaquettes on each cell, in one complex root.
    rows=len(SITES)*len(PLANES); columns=4*len(SITES)
    curl=np.zeros((rows,columns),complex); gauge=np.zeros((columns,len(SITES)),complex)
    phases=[1.,1.,1.,np.exp(1j*theta)]
    def col(site,d):return 4*SITES.index(site)+d
    for n,site in enumerate(SITES):
        for d in range(4):
            gauge[col(site,d),n]-=1
            gauge[col(site,d),SITES.index(advance(site,d))]+=phases[d]
        for k,(d,e) in enumerate(PLANES):
            row=6*n+k
            curl[row,col(site,d)]+=1;curl[row,col(site,e)]-=1
            curl[row,col(advance(site,d),e)]+=phases[d]
            curl[row,col(advance(site,e),d)]-=phases[e]
    data=np.linalg.eigvalsh(curl.conj().T@curl)
    wanted=sorted(3*[4*math.sin(theta/2)**2+sum(4*math.sin(math.pi*k/L)**2 for k in v) for v in SITES])
    nz=data[data>1e-9]
    assert len(nz)==3*len(SITES) and np.max(abs(nz-wanted))<1e-11
    return {'complex_coordinates':columns,'gauge_rank':int(np.linalg.matrix_rank(gauge)),
            'charged_complex_physical_modes':len(nz),'max_curl_gauge':float(np.max(abs(curl@gauge))),
            'max_eigenvalue_error':float(np.max(abs(nz-wanted)))}


def ring(blocks):
    h=np.zeros((4*N,4*N),complex)
    for s,u in enumerate(reversed(blocks)):
        a=slice(N*s,N*(s+1)); j=(s+1)%4;c=slice(N*j,N*(j+1))
        h[c,a]=-T*u; h[a,c]=-T*u.conj().T
    return h


def generators():
    for i,j in ROOTS:
        unit=np.zeros((N,N),complex);unit[i,j]=1
        yield (unit+unit.conj().T)/2
        yield (unit-unit.conj().T)/(2j)
    for k in range(1,N):
        yield np.diag([1]*k+[-k]+[0]*(N-k-1))/math.sqrt(2*k*(k+1))


def bh_per_face(h,b,mixed):
    V=np.diag(np.exp(1j*h*b)); base=([UNIT,V,V] if mixed else [UNIT]*4)
    ids=([0,1,0,2] if mixed else [0,1,2,3]); backwards=[False,False,True,True]
    edges=[base[r].conj().T if rev else base[r] for r,rev in zip(ids,backwards)]
    vals,states=np.linalg.eigh(ring(edges)); gaps=vals[N:,None]-vals[None,:N]
    assert np.min(gaps)>1.999999
    metric=0.
    for r in range(len(base)):
        for G in generators():
            de=1j*G@base[r]
            changes=[(de.conj().T if rev else de) if idx==r else np.zeros_like(de) for idx,rev in zip(ids,backwards)]
            inter=states[:,N:].conj().T@ring(changes)@states[:,:N]
            metric+=float(np.sum(abs(inter/gaps)**2))
    return metric


def projected_fast(h,b,I):
    def value(s):
        return 3*len(SITES)*(bh_per_face(h,s,False)+bh_per_face(h,s,True))/I
    step=.0001
    return value(b), -(value(b+step)-value(b-step))/(2*step)


def face_hessian(b):
    # Nonlinear paths excite every direction and color. Independently sum the
    # lowest 4 eigenvalues of each original 16-orbital ring for both signs.
    rng=np.random.default_rng(3343); background=[UNIT]*3+[np.diag(np.exp(1j*b*H))]
    fields={}; diag={}
    for n,d in itertools.product(SITES,range(4)):
        v=rng.normal(size=(N,N))+1j*rng.normal(size=(N,N)); v=(v+v.conj().T)/4
        v-=UNIT*np.trace(v)/N;fields[n,d]=v;diag[n,d]=np.linalg.eigh(v)
    predicted=0.
    for n,(d,e) in itertools.product(SITES,PLANES):
        v=fields[n,d]+background[d]@fields[advance(n,d),e]@background[d].conj().T
        v-=background[e]@fields[advance(n,e),d]@background[e].conj().T+fields[n,e]
        predicted+=float(np.trace(v@v).real)*T/16
    def exact(eps):
        links={}
        for (n,d),(w,v) in diag.items(): links[n,d]=((v*np.exp(1j*eps*w))@v.conj().T)@background[d]
        total=0.
        for n,(d,e) in itertools.product(SITES,PLANES):
            edge=[links[n,d],links[advance(n,d),e],links[advance(n,e),d].conj().T,links[n,e].conj().T]
            total+=float(sum(np.linalg.eigvalsh(ring(edge))[:N])+2*T*N)
        return total
    approx=[(exact(x)+exact(-x))/(2*x*x) for x in (.004,.002)]
    ex=(4*approx[1]-approx[0])/3
    assert abs(ex-predicted)<1e-6
    return {'quadratic_prediction':predicted,'centered_filled_energy_over_step_squared':approx,
            'extrapolation_error':ex-predicted}


def run():
    tables=[]
    for h,angles,I in [(H,[.35,.55,.75],1e12),(H_MAIN,[.1875,.375,.75],1e4)]:
        rs=[]
        for b in angles:
            row=frequencies_and_force(h,b,I)
            energy,force=projected_fast(h,b,I)
            row.update({'b':b,'projected_fast_geometric_energy':energy,'projected_fast_geometric_force':force,
                        'max_real_oscillator_rms_width':1/math.sqrt(4*I*row['min_Omega'])})
            eps=.00001
            fd=(frequencies_and_force(h,b-eps,I)['root_zero_point']-frequencies_and_force(h,b+eps,I)['root_zero_point'])/(2*eps)
            assert abs(fd-row['outward_generalized_force'])<1e-8
            rs.append(row)
        tables.append({'h':list(h),'I':I,'samples':rs})
    return {'spatial_cells':[L]*3,'t':T,'charged_roots':len(ROOTS),'panels':tables,
            'one_root_real_space':real_space_modes(.55),'nonlinear_all_faces_hessian':face_hessian(.55)}


def close(a,b):
    if isinstance(a,dict):
        if a.keys()!=b.keys(): return False
        for key,value in a.items():
            if key=='extrapolation_error':
                # Small residual of differences of order-one band energies.
                if abs(value-b[key])>3e-8: return False
            elif not close(value,b[key]): return False
        return True
    if isinstance(a,list): return len(a)==len(b) and all(close(v,w) for v,w in zip(a,b))
    return math.isclose(a,b,abs_tol=3e-14,rel_tol=1e-7)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true');args=parser.parse_args()
    result=run(); target=HERE/'independent_results.json'
    if args.check:
        if not close(result,json.loads(target.read_text(encoding='utf-8'))):raise SystemExit('3343 independent results differ')
        print('3343 finite lattice root modes, filled rings and fast-band metric verified')
    else:
        target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
