"""Finite flux backgrounds, their actual occupied energy, and a six-step local probe."""
import argparse
import importlib.util
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
P=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
spec=importlib.util.spec_from_file_location("parent3377",HERE/"../3377/check.py")
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
STEPS=np.vstack([np.zeros(3,int),np.eye(3,dtype=int)])
I=np.eye(2)


def data(shear):
    _,site,scalar,spin=old.params(shear)
    hops=scalar[:,None,None]*I+1j*np.einsum("la,aij->lij",spin,old.SIG)
    wt=np.sqrt(scalar**2+np.sum(spin**2,axis=1))
    return site,hops,wt


def signs(n,flux):
    return np.array([1,1,(-1)**(int(n[0])%2),(-1)**(int(n[0]+n[1])%2)]) if flux else np.ones(4)


def loops(shear,flux):
    _,hops,w=data(shear)
    unit=hops/w[:,None,None]
    result=[]
    for a,b,c in itertools.combinations(range(4),3):
        n=np.zeros(3,int)
        word=I
        abel=1
        for forward,j in zip([True,False]*3,[a,b,c,a,b,c]):
            if forward:n+=STEPS[j]
            s=signs(n,flux)[j]
            word=s*(unit[j] if forward else unit[j].conj().T)@word
            abel*=s
            if not forward:n-=STEPS[j]
        assert np.linalg.norm(n)==0 and abel==(-1 if flux else 1)
        result.append(float(np.trace(word).real/2))
    return result


def magnetic_bonds(hops, flux):
    centers=list(itertools.product(range(2),repeat=2))
    fixed=np.zeros((4,8,8),complex)
    for b,coord in enumerate(centers):
        n=np.array([*coord,0])
        for j,step in enumerate(STEPS):
            a=centers.index(tuple((n-step)[:2]%2))
            fixed[j,2*b:2*b+2,2*a:2*a+2]=signs(n,flux)[j]*hops[j]
    return fixed


def supercell(shear,L,flux):
    site,hops,w=data(shear)
    fixed=magnetic_bonds(hops,flux)
    delta=abs(site[1]-site[0])/2
    mass=[]
    six=[]
    for i in range(L//2):
        axes=[np.array([i]),np.arange(L//2),np.arange(L)]
        grid=np.stack(np.broadcast_arrays(*np.ix_(*axes)),axis=-1).reshape(-1,3)*2*math.pi/L
        phase=np.exp(-1j*grid@STEPS.T)
        block=np.einsum("kl,lab->kab",phase,fixed)
        s=np.linalg.svd(block,compute_uv=False)
        sq=delta**2+s*s
        mass.append(np.mean(np.sqrt(sq)))
        six.append(np.mean(sq**3))
    deg=L-1
    a,b=delta**2,delta**2+sum(w)**2
    center=(a+b)/2
    rho=(b-a)/(b+a)
    binomial=math.prod(abs((.5-j)/(j+1)) for j in range(deg+1))
    # Factor 2 for two occupied states, 2 for finite versus infinite averages.
    err=4*math.sqrt(center)*binomial*rho**(deg+1)/(1-rho)
    return {"filled_energy_per_cell":sum(site)-2*np.mean(mass),"absolute_thermodynamic_error_bound":err,
            "A_one_spin_sixth_central_moment":np.mean(six)}


def quench(shear,L=12):
    """Same microscopic orbital phases before and after a prescribed fast sign switch."""
    site,hops,_=data(shear)
    axes=[np.arange(L//2),np.arange(L//2),np.arange(L)]
    k=np.stack(np.broadcast_arrays(*np.ix_(*axes)),axis=-1).reshape(-1,3)*2*math.pi/L
    phase=np.exp(-1j*k@STEPS.T)
    systems=[]
    for flux in [False,True]:
        block=np.einsum("kl,lab->kab",phase,magnetic_bonds(hops,flux))
        h=np.zeros((len(k),16,16),complex)+np.diag(np.repeat(site,8))
        h[:,8:,:8]=block
        h[:,:8,8:]=block.conj().swapaxes(1,2)
        systems.append(np.linalg.eigh(h))
    e0,v0=systems[0]
    ep,vp=systems[1]
    weight=(abs(vp.conj().swapaxes(1,2)@v0[:,:,:8])**2).sum(axis=2)
    work=(np.sum(weight*ep,axis=1)-np.sum(e0[:,:8],axis=1)).mean()/4
    excess=(np.sum(weight*ep,axis=1)-np.sum(ep[:,:8],axis=1)).mean()/4
    return {"side":L,"sudden_switch_matter_work":work,"excess_above_new_filled_ground":excess,
            "conduction_electrons_per_primitive_cell":weight[:,8:].sum(axis=1).mean()/4}


def flat_checks():
    site,hops,w=data(0)
    unit=hops/w[:,None,None]
    def g(n):
        out=I
        for j in range(3):
            out=out@np.linalg.matrix_power(unit[j+1],int(n[j]))
        return out
    for n in itertools.product(range(-2,3),repeat=3):
        for j in range(4):
            val=g(n).conj().T@(signs(n,True)[j]*unit[j])@g(np.array(n)-STEPS[j])
            np.testing.assert_allclose(val,I,atol=2e-14)
    finite=[]
    for L in [P["small_real_space_torus"],P["topological_twist_test_side"]]:
        axes=[np.arange(L)+(.5 if L%4==2 else 0)]*3
        k=2*math.pi/L*np.stack(np.meshgrid(*axes,indexing="ij"),axis=-1).reshape(-1,3)
        s=np.exp(-1j*k@STEPS.T)@w
        e=sum(site)-2*np.mean(np.sqrt(((site[1]-site[0])/2)**2+abs(s)**2))
        exact=supercell(0,L,True)["filled_energy_per_cell"]
        assert abs(e-exact)<1e-12
        finite.append({"side":L,"unwound_scalar_boundary_sign":(-1)**(L//2),
                       "unfolded_energy":e,"magnetic_cell_energy":exact})
    return finite


def compute():
    checks=flat_checks()
    results=[]
    for shear in P["shears"]:
        wc=[loops(shear,f) for f in [False,True]]
        _,_,w=data(shear)
        loop_moment=sum(6*(wc[1][j]-wc[0][j])*np.prod(w[list(ids)]**2)
                        for j,ids in enumerate(itertools.combinations(range(4),3)))
        sizes=[]
        for L in P["physical_torus_sides"]:
            e0,ep=[supercell(shear,L,f) for f in [False,True]]
            diff=ep["filled_energy_per_cell"]-e0["filled_energy_per_cell"]
            err=ep["absolute_thermodynamic_error_bound"]+e0["absolute_thermodynamic_error_bound"]
            assert abs(ep["A_one_spin_sixth_central_moment"]-e0["A_one_spin_sixth_central_moment"]-loop_moment)<2e-13
            sizes.append({"L":L,"zero":e0,"pi":ep,"pi_minus_zero":diff,
                          "thermodynamic_difference_interval":[diff-err,diff+err],
                          "competing_K_threshold":-diff/8})
        assert sizes[-1]["thermodynamic_difference_interval"][1]<0
        results.append({"shear":shear,"zero_holonomy_half_traces":wc[0],"pi_holonomy_half_traces":wc[1],
                        "local_sixth_moment_increase":loop_moment,"torus":sizes})
    site,_,w=data(0)
    n=np.array(old.P["lab_holdout_direction"],float)
    n/=np.linalg.norm(n)
    held=[]
    for length in old.P["finite_lab_momenta_in_that_direction"]:
        phase=np.exp(-1j*length*n)
        scalar=w[0]+w[1:]@phase
        rad=math.sqrt(((site[1]-site[0])/2)**2+abs(scalar)**2)
        speed=np.real(scalar.conjugate()*(-1j*w[1:]*phase))/rad
        held.append({"q":length,"upper_scalar_energy":site.mean()+rad,"upper_group_lab":speed.tolist()})
    return {"flat_scalar_reduction":checks,"backgrounds":results,"unwound_oblique_holdout":held,
            "sudden_switch":[quench(s) for s in P["shears"]]}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    else:assert math.isclose(a,b,rel_tol=1e-10,abs_tol=5e-12),(a,b)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    r=compute()
    path=HERE/"results.json"
    if args.check:
        compare(r,json.loads(path.read_text(encoding="utf8")))
        print("3382 flux backgrounds, scalar twist and six-step moment verified")
    else:
        path.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n",encoding="utf8")
