"""Eight CAR modes. Sector-resolved finite-temperature work, physical spin seam and half-flux test."""
import argparse
import itertools
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ID=np.eye(2)
SX=np.array([[0,1],[1,0]])
SY=np.array([[0,-1j],[1j,0]])
SZ=np.diag([1,-1])
SING=np.array([0,1,-1,0])/math.sqrt(2)


def spin(a,x):
    return math.cos(a/2)*ID-1j*math.sin(a/2)*x


def inputs():
    rz,ry,rx=spin(math.pi/3,SZ),spin(math.pi/2,SY),spin(math.pi/3,SX)
    return {label:np.kron(unit,ID)@SING for label,unit in
            (("XY",rz@ry@rx),("YX",rz@rx@ry))}


def geom(K,lock):
    if K==0:
        return 2*math.pi,math.pi
    if lock=="L":
        return 2*math.pi,2*math.pi/(1+math.sqrt(1-K))
    z=math.sqrt(abs(K))
    sn=math.sin if K>0 else math.sinh
    return 2*math.pi*sn(z)/z,4*math.pi*sn(z/2)**2/abs(K)


def fock(J,phi,omega,U):
    """Upper seam spin phases parallel to the path normal; U=None projects out doublons."""
    masks=[(1<<s)|(1<<t) for s,t in itertools.combinations(range(8),2)
           if U is not None or s//2!=t//2]
    index={b:j for j,b in enumerate(masks)}
    h=np.zeros((len(masks),len(masks)),complex)
    for col,b in enumerate(masks):
        if U is not None:
            h[col,col]=U*sum((b>>(2*j))&3==3 for j in range(4))
        for site,spin_i in itertools.product(range(4),range(2)):
            i,j=2*site+spin_i,2*((site+1)%4)+spin_i
            if not b&(1<<i) or b&(1<<j): continue
            target=b^(1<<i)^(1<<j)
            if target not in index: continue
            between=((1<<max(i,j))-1)^((1<<(min(i,j)+1))-1)
            sign=(-1)**((b&between).bit_count())
            phase=phi-(1-2*spin_i)*omega/2 if site==3 else 0.
            h[index[target],col]=-J*sign*np.exp(1j*phase)
    diag=np.diag(h).copy()
    h=h+h.conj().T-np.diag(diag)
    return h,masks


def spectrum(E,T):
    p=np.exp(-E/T)
    return p.sum(),p@E


def thermal(ze,T):
    z,e=ze
    return np.array([-T*math.log(z),e/z])


def soft(J,phi,T,U):
    def groups(flux):
        h,masks=fock(J,flux,0,U)
        spin_n=np.array([(b&85).bit_count() for b in masks])
        groups={n:spectrum(np.linalg.eigvalsh(h[np.ix_(spin_n==n,spin_n==n)]),T) for n in (1,2)}
        joint,triplet=np.array(groups[1]),np.array(groups[2])
        return np.array([thermal(joint-triplet,T),thermal(triplet,T)])
    return groups(phi)-groups(0.)


def project(masks,v):
    cols=list(itertools.combinations(range(4),2))
    basis=np.zeros((len(masks),len(cols)),complex)
    for m,(i,j) in enumerate(cols):
        for s,t in itertools.product(range(2),repeat=2):
            basis[masks.index((1<<(2*i+s))|(1<<(2*j+t))),m]=v[2*s+t]
    return basis


def raw_hard(J,phi,T,omega):
    bins=np.array([[1,0,0,0],[0,0,0,1],[0,1,np.exp(1j*omega/2),0],
                   [0,1,-np.exp(1j*omega/2),0]],complex)
    bins[2:]/=math.sqrt(2)
    shifts=(-omega/2,omega/2,0.,math.pi)
    def groups(flux):
        h,masks=fock(J,flux,omega,None)
        blocks=[]
        for v,shift in zip(bins,shifts):
            basis=project(masks,v)
            heff=basis.conj().T@h@basis
            assert np.linalg.norm(h@basis-basis@heff)<5e-14
            exact=np.linalg.eigvalsh(heff)
            single=-2*J*np.cos((2*math.pi*np.arange(4)+(flux+shift))/4)
            reference=sorted(x+y for x,y in itertools.combinations(single,2))
            np.testing.assert_allclose(exact,reference,rtol=1e-12,atol=1.e-13)
            blocks.append(thermal(spectrum(exact,T),T))
        base=project(masks,SING)
        proj=base@base.conj().T
        return np.array(blocks),np.linalg.norm(h@proj-proj@h,2)
    b,comm=groups(phi)
    zero,_=groups(0)
    return b-zero,bins,comm


def record(w,d):
    work,u=w@d
    return dict(work=work,heat=u-work,weights=list(w))


def magnetization_bath(J,phi,T,omega):
    """An alternative spin-resolving bath with a complete canonical law in each S_z sector."""
    def thermals(flux):
        h,masks=fock(J,flux,omega,None)
        spins=np.array([(b&85).bit_count() for b in masks])
        return np.array([thermal(spectrum(np.linalg.eigvalsh(h[np.ix_(spins==n,spins==n)]),T),T)
                         for n in (0,1,2)])
    return record(np.array([.25,.5,.25]),thermals(phi)-thermals(0.))


def compute():
    result={}
    for K,lock in itertools.product((-.04,0.,.04),("L","r")):
        L,A=geom(K,lock)
        J=math.exp(-.7*(L/(2*math.pi)-1))
        phi=1.8*A/math.pi
        item={}
        for T in (.4,.8):
            hard,bins,_=raw_hard(J,phi,T,0.)
            finite=soft(J,phi,T,32)
            assert np.linalg.norm(hard[0]-finite[1])<1e-13
            stiff=soft(J,phi,T,None)
            np.testing.assert_allclose(stiff,np.array([hard[3],hard[0]]),atol=1e-12)
            row={}
            for name,pair in inputs().items():
                w=abs(bins.conj()@pair)**2
                row[name+"_compensated"]=record(w,hard)
                row[name+"_soft32"]=record(np.array([w[3],1-w[3]]),finite)
            if K>0:
                omega=K*A
                curved,bins,comm=raw_hard(J,phi,T,omega)
                row["ordinary_singlet_commutator_norm"]=comm
                row["single_seam_singlet_to_T0_probability"]=math.sin(omega/4)**2
                for name,pair in inputs().items():
                    w=abs(bins.conj()@pair)**2
                    row[name+"_no_compensation"]=record(w,curved)
                    np.testing.assert_allclose([w[0],w[1],w[2]+w[3]],[.25,.25,.5],atol=2e-14)
                row["magnetization_only_bath_either_input"]=magnetization_bath(J,phi,T,omega)
            if K==0 and lock=="L":
                diagnostic={}
                for U in (None,32):
                    at_pi=soft(J,math.pi,T,U)
                    diagnostic[str(U)]=dict(singlet=at_pi[0,0],triplet=at_pi[1,0])
                    assert at_pi[0,0]>0>at_pi[1,0]
                row["half_flux_diagnostic"]=diagnostic
            item[str(T)]=row
        result[f"K{K}_{lock}"]=item
    return result


def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for key in x: compare(x[key],y[key])
    else:
        np.testing.assert_allclose(x,y,rtol=4e-11,atol=5e-12)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    dst=HERE/"independent_results.json"
    nums=compute()
    if p.parse_args().check:
        compare(nums,json.loads(dst.read_text(encoding="utf8")))
        print("2983 two identical fermions: CAR, ordered-spin twist, heat and spin-seam checks OK")
    else:
        dst.write_text(json.dumps(nums,indent=2)+"\n",encoding="utf8")
