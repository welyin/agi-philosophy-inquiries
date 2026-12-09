"""One s and two p orbitals shared by three actual bonds on a bipartite sheet."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np

HERE=Path(__file__).resolve().parent
PAR=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
NORM=np.array([[1.,0.],[-.5,math.sqrt(3)/2],[-.5,-math.sqrt(3)/2]])
DELTA=PAR["p_detuning"]
AREA=3*math.sqrt(3)/2
EYE=np.eye(2)


def amplitudes(d):
    return d*np.exp((1-np.sum(d*d,axis=-1,keepdims=True))/2)


def meshes(n):
    w=np.exp(2j*np.pi*np.arange(n)/n)
    x,y=np.meshgrid(w,w,indexing="ij")
    return np.stack((np.ones_like(x),x,y),axis=-1)


def energy(phases,d):
    arm=phases@amplitudes(d)
    norm=np.sum(abs(arm)**2,axis=-1)
    return float(np.mean((DELTA-np.sqrt(DELTA**2+4*norm))/2))


def d_bonds(direction):
    c,u,w=direction
    return NORM@np.diag([c+u,c-u])+[w,0.]


def ray(phases,change):
    # Straight Cartesian velocities suffice since the reference has zero force and stress.
    rad=np.sum(NORM*change,axis=1)[:,None]
    d1=change-NORM*rad
    d2=NORM*(rad**2-np.sum(change*change,axis=1)[:,None])-2*rad*change
    arm=phases@NORM
    first=phases@d1
    second=phases@d2
    square=np.sum(abs(arm)**2,axis=-1)
    gp=2*np.sum(arm.conj()*first,axis=-1).real
    gpp=2*np.sum(abs(first)**2+(arm.conj()*second).real,axis=-1)
    gap=np.sqrt(DELTA**2+4*square)
    return float(np.mean(2*gp**2/gap**3-gpp/gap))


def macro(n):
    p=meshes(n)
    e0=energy(p,NORM)
    C,U,W=[ray(p,d_bonds(i)) for i in np.eye(3)]
    X=(ray(p,d_bonds((0,1,1)))-U-W)/2
    rel=U-X*X/W
    assert abs(C-U-X)<2e-12 and abs(U-W)<2e-12
    strain=PAR["log_dilation_or_area_preserving_shear"]
    def at(u,w):
        return energy(p,NORM@np.diag(np.exp([u,-u]))+[w,0.])
    def minimized(u):
        w=-u*X/W
        step=.00001
        for _ in range(4):
            plus,zero,minus=at(u,w+step),at(u,w),at(u,w-step)
            w-=.5*step*(plus-minus)/(plus+minus-2*zero)
        return w,at(u,w)
    loads=[]
    for u in (-strain,strain):
        w,final=minimized(u)
        du=.00001
        force=(at(u+du,w)-at(u-du,w))/(2*du)
        loads.append(dict(shear=u,relaxed_B_x=w,clamped_work=at(u,0)-e0,
                          relaxed_work=final-e0,external_shear_force=force))
    density=(PAR["mass_A"]+PAR["mass_B"])/AREA
    bulk=C/(4*AREA)
    shear=rel/(4*AREA)
    return dict(mesh=n,energy_per_cell=e0,bulk_log_curvature=C,
                clamped_shear=U,relative_shift_curvature=W,shear_shift_cross=X,
                radial_channel=(U+X)/2,angular_channel=(U-X)/2,relaxed_shear=rel,
                internal_shift_per_shear=-X/W,compression_modulus=bulk,shear_modulus=shear,
                sound_T=math.sqrt(shear/density),sound_L=math.sqrt((bulk+shear)/density),
                loads=loads)


def torus(size):
    nc=size**2
    dim=4*nc
    t=np.zeros((nc,2*nc))
    delta=np.zeros((dim,nc,2*nc))
    edges=[]
    for i in range(size):
        for j in range(size):
            a=i*size+j
            for (di,dj),n in zip(((0,0),(1,0),(0,1)),NORM):
                b=(i+di)%size*size+(j+dj)%size
                bs=slice(2*b,2*b+2)
                t[a,bs]=n
                derivative=EYE-n[:,None]*n[None,:]
                for k in range(2):
                    delta[4*a+k,a,bs]-=derivative[k]
                    delta[4*b+2+k,a,bs]+=derivative[k]
                edges.append((a,b,bs,n))
    matrix=t@t.T
    s,u=np.linalg.eigh(matrix)
    gap=np.sqrt(DELTA**2+4*s)
    weight=(u*(-1/gap))@u.T
    grad_t=2*weight@t
    fan=4/(gap[:,None]*gap[None,:]*(gap[:,None]+gap[None,:]))
    # Differentiate Tr f(T T^t) twice, including the explicit second derivative of each arm.
    g1=delta@t.T
    g1+=g1.transpose(0,2,1).copy()
    g1=(u.T@g1)@u
    hess=(g1*fan).reshape(dim,-1)@g1.reshape(dim,-1).T
    hess+=2*(weight@delta).reshape(dim,-1)@delta.reshape(dim,-1).T
    for a,b,bs,n in edges:
        v=grad_t[a,bs]
        local=(v@n)*(np.outer(n,n)-EYE)-np.outer(v,n)-np.outer(n,v)
        sa,sb=slice(4*a,4*a+2),slice(4*b+2,4*b+4)
        hess[sa,sa]+=local
        hess[sb,sb]+=local
        hess[sa,sb]-=local
        hess[sb,sa]-=local
    evals=np.linalg.eigvalsh(hess)
    assert np.max(abs(hess-hess.T))<2e-13
    initial=float(np.sum((DELTA-gap)/2))
    # An untrained non-affine displacement and a direct finite-amplitude all-fermion sea.
    rng=np.random.default_rng(90217)
    vector=rng.normal(size=dim)
    vector/=np.linalg.norm(vector)
    def distorted(amp,pattern):
        tt=t.copy()
        for a,b,bs,n in edges:
            d=n+amp*(pattern[4*b+2:4*b+4]-pattern[4*a:4*a+2])
            tt[a,bs]=amplitudes(d)
        singular=np.linalg.svd(tt,compute_uv=False)
        return float(np.sum((DELTA-np.sqrt(DELTA**2+4*singular**2))/2))
    step=.002
    finite=(distorted(step,vector)+distorted(-step,vector)-2*initial)/step**2
    curvature=float(vector@hess@vector)
    assert abs(finite-curvature)<2e-5
    # The same half-reciprocal-vector pattern on all even sides.
    phases=np.repeat((-1.)**np.arange(size),size)
    space=np.kron(phases[:,None],np.eye(4))
    band,axes=np.linalg.eigh(space.T@hess@space/nc)
    pol=axes[:,0]
    pol*=np.sign(pol[np.argmax(abs(pol))])
    pattern=space@pol
    amp=.05
    offset=(distorted(amp,pattern)-initial)/nc
    other=(distorted(-amp,pattern)-initial)/nc
    assert abs(other-offset)<1e-13
    fixed_pol=np.tile([math.sqrt(3/8),math.sqrt(1/8)],2)
    fixed=space@fixed_pol
    fwork=(distorted(amp,fixed)-initial)/nc
    fstep=1e-4
    fhold=(distorted(amp+fstep,fixed)-distorted(amp-fstep,fixed))/(2*fstep*nc)
    return dict(side=size,cells=nc,hessian_dimension=dim,smallest_eigenvalues=evals[:9].tolist(),
                negative=int(sum(evals < -1e-8)),zero=int(sum(abs(evals)<1e-8)),
                largest=float(evals[-1]),nonuniform_probe_curvature=curvature,
                nonuniform_energy_difference_curvature=finite,
                stripe_curvature=float(band[0]),stripe_polarization=pol.tolist(),
                stripe_amplitude=amp,stripe_energy_change_per_cell=offset,
                same_stripe_curvature=float(fixed@hess@fixed/nc),
                same_stripe_energy_change_per_cell=fwork,same_stripe_holding_force_per_cell=fhold)


def calculate():
    m=[macro(n) for n in PAR["bulk_meshes"]]
    strip=.3
    n=PAR["bulk_meshes"][-1]
    integral_error=4*20000*math.exp(-strip*n)/(1-math.exp(-strip*n))
    return dict(inputs=PAR,bulk=m,periodic_samples=[torus(n) for n in PAR["finite_torus_sizes"]],
                two_axis_trapezoid_absolute_bound=integral_error,
                per_cell_at_zero_strain=[0,m[-1]["energy_per_cell"],m[-1]["energy_per_cell"]+DELTA,2*DELTA])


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
        assert math.isclose(a,b,rel_tol=2e-6,abs_tol=2e-8),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    path=HERE/"results.json"
    result=calculate()
    if parser.parse_args().check:
        compare(result,json.loads(path.read_text(encoding="utf8")))
        print("3568 shared orbitals, filled sea, relaxed strain and finite all-node Hessians verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
