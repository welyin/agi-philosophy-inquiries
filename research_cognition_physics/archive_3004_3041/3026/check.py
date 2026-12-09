"""Competing bosonic and fermionic pair ports on the same autonomous ring support."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def exp_s(j, q, d):
    fac = math.factorial
    return math.exp(d*d/2)*math.sqrt(fac(j)*fac(q))*sum(
        d**(j+q-2*l)/(fac(q-l)*fac(j-l)*fac(l)) for l in range(min(q,j)+1))


def material(config, old, cap, blocked):
    k = [2*math.pi*n/old["ring_length"] for n in config["dirac_harmonics"]]
    m, md, vel = old["nominal_mass"], config["dirac_mass"], config["dirac_velocity"]
    nu = np.hypot(m,k)
    vks = vel*np.array(k)
    E = np.hypot(md,vks)
    B = config["compression_stabilizer"]
    assert B>2*sum(vks[1:])
    active=(1 if blocked else 2,2)
    bounds=(cap,cap,cap,*active)
    labels=sorted((r for r in itertools.product(*(range(b+1) for b in bounds)) if sum(r)<=cap),
                  key=lambda r:(sum(r),r))
    index={r:i for i,r in enumerate(labels)}
    # H_material = A exp(-s) + Bmat exp(s) + Cmat. The scalar_linear term is separate.
    A,Bmat,Cmat=np.zeros((3,len(labels),len(labels)))
    vacuum_slope=sum(-deg*p*p/(2*w) for deg,p,w in zip((1,2,2),k,nu))
    vacuum_slope+=sum(2*p*p/w for p,w in zip(vks[1:],E[1:]))
    linear=B-vacuum_slope
    for i,r in enumerate(labels):
        A[i,i]+=B
        Cmat[i,i]-=B+(0 if blocked else md)
        for n in range(3):
            N = r[n]
            deg = 1 if n==0 else 2
            A[i,i]+=(2*N+deg/2)*(nu[n]**2+k[n]**2)/(2*nu[n])
            Bmat[i,i]+=(2*N+deg/2)*m*m/(2*nu[n])
            if sum(r)<cap:
                s=list(r)
                s[n]+=1
                j=index[tuple(s)]
                counts=math.sqrt((2*N+1)*(2*N+2)) if n==0 else 2*(N+1)
                amp=m*m*counts/(4*nu[n])
                A[i,j]=A[j,i]=-amp
                Bmat[i,j]=Bmat[j,i]=amp
        for n in (1,2):
            N=r[2+n]
            count=active[n-1]
            z=2*N-count
            A[i,i]+=vks[n]**2/E[n]*z
            Cmat[i,i]+=md**2/E[n]*z
            if N<count and sum(r)<cap:
                s=list(r)
                s[2+n]+=1
                j=index[tuple(s)]
                amp=math.sqrt((N+1)*(count-N))*md*vks[n]/E[n]
                A[i,j]=A[j,i]=amp
                Cmat[i,j]=Cmat[j,i]=-amp
    return labels, A, Bmat, Cmat, linear


def shapes(n,omega,d,linear):
    plus=np.array([[exp_s(j,q,d) for q in range(n)] for j in range(n)])
    minus=plus*(-1.)**np.add.outer(np.arange(n),np.arange(n))
    step=d*linear*np.sqrt(np.arange(1,n))
    mech=np.diag(omega*(np.arange(n)+.5))+np.diag(step,1)+np.diag(step,-1)
    return minus,plus,mech


def solve(config,old,cap,ngeom,blocked,certify):
    length=old["ring_length"]
    k=2*math.pi/length
    m,md,d=old["nominal_mass"],config["dirac_mass"],old["shape_zero_point"]
    w=math.hypot(k,m)
    vk=config["dirac_velocity"]*k
    gB=d*m*m/w
    gD=d*md*vk/math.hypot(md,vk)
    assert math.isclose(math.hypot(md,vk),w)
    common_T=math.pi/(2*math.hypot(gB,math.sqrt(2)*gD))
    local_T=math.pi/(2*math.hypot(gB,math.sqrt(1 if blocked else 2)*gD))
    biglabels,A,B,C,linear=material(config,old,cap+1,blocked)
    labels=[r for r in biglabels if sum(r)<=cap]
    n=len(labels)
    dshape=ngeom+3
    minus,plus,mech=shapes(dshape,2*w,d,linear)
    matrices=(A,B,C,np.eye(len(biglabels)))
    shapes_all=(minus,plus,np.eye(dshape),mech)
    H=sum(np.kron(M[:n,:n],S[:ngeom,:ngeom]) for M,S in zip(matrices,shapes_all))
    vals,V=np.linalg.eigh(H)
    columns=V[1]*V
    def row_probability(t):
        psi=(columns@np.exp(-1j*t*vals)).reshape(n,ngeom)
        p=abs(psi)**2
        ib=labels.index((0,1,0,0,0))
        ie=labels.index((0,0,0,1,0))
        return dict(boson_pair_and_ground=float(p[ib,0]),dirac_pair_and_ground=float(p[ie,0]),
                    original_phonon_and_no_pair=float(p[0,1]),
                    other=float(1-p[ib,0]-p[ie,0]-p[0,1]),
                    joint_real_interference=float(2*(psi[ib,0].conjugate()*psi[ie,0]).real))
    row=dict(reference_time=common_T,predicted_resonance_time=local_T, half=row_probability(common_T/2),
             common=row_probability(common_T), adjusted=row_probability(local_T))
    if certify:
        # Outside rows are a union of two disjoint rectangles. H acts on finite input columns.
        outer1=sum(np.kron(M[n:,:n],S[:,:ngeom]) for M,S in zip(matrices,shapes_all))
        outer2=sum(np.kron(M[:n,:n],S[ngeom:,:ngeom]) for M,S in zip(matrices,shapes_all))
        out=np.concatenate((outer1,outer2))
        projected=(out@V)*V[1]
        rms2=np.sum((projected.T@projected)*np.sinc(np.subtract.outer(vals,vals)*local_T/math.pi))
        assert rms2>=0
        ratio=d*math.sqrt(dshape+1)/(dshape+1-(ngeom-1))
        tail=math.sqrt(sum(exp_s(dshape,j,d)**2 for j in range(ngeom))/(1-ratio*ratio))
        tail_op=tail*(np.linalg.norm(A,np.inf)+np.linalg.norm(B,np.inf))
        row["norm_error_any_time_through_adjusted"]=float(local_T*(math.sqrt(rms2)+tail_op))
        row["dimension"]=n*ngeom
    return row


def compute(config):
    old=json.loads((HERE/config["parent"]).read_bytes())
    assert old["physical_band_maximum"]==2 and config["dirac_harmonics"]==[0,1,2]
    data={}
    for name in config["branch_order"]:
        blocked=name=="blocked"
        fine=None
        for j,(cap,n) in enumerate(zip(config["pair_cutoffs"],config["support_cutoffs"])):
            result=solve(config,old,cap,n,blocked,j==1)
            if fine is not None:
                result["coarse_common_port_change"]=max(abs(result["common"][k]-fine["common"][k])
                    for k in ("boson_pair_and_ground","dirac_pair_and_ground","original_phonon_and_no_pair"))
            fine=result
        data[name]=fine
    k=2*math.pi/old["ring_length"]
    v=config["dirac_velocity"]
    md=config["dirac_mass"]
    fixed=[]
    for n in (1,2):
        p=v*n*k
        w=math.hypot(md,p)
        fixed.append(dict(mode=n, gap=2*w, single_direction_force_strength=(md*p/w)**2,
                          sea_line_strength=2*(md*p/w)**2,
                          joint_clamp_weight=2*(md*p/w)**2+old["nominal_mass"]**4/(old["nominal_mass"]**2+(n*k)**2)))
    mode_ids=np.array([1.,2.])
    sine=np.sin(2*math.pi*np.outer(mode_ids,mode_ids)/5)
    hopping=(2/5)*(v*k*mode_ids)@sine
    np.testing.assert_allclose(2*sine@hopping,v*k*mode_ids,atol=1e-14)
    contrast=data["sea"]["common"]["dirac_pair_and_ground"]-data["blocked"]["common"]["dirac_pair_and_ground"]
    slack=contrast-sum(data[s]["norm_error_any_time_through_adjusted"] for s in ("sea","blocked"))
    assert slack>2*config["joint_detector_absolute_halfwidth"]
    return dict(settings=data,locked_force_spectrum=fixed,five_site_hopping=hopping.tolist(),
                second_to_first_unblocked_spectral_weight=fixed[1]["sea_line_strength"]/fixed[0]["sea_line_strength"],
                common_time_dirac_passive_contrast=contrast,contrast_after_truncation=slack)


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
        np.testing.assert_allclose(a,b,atol=1e-8,rtol=1e-8)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    flag=ap.add_mutually_exclusive_group(required=True)
    flag.add_argument("--check",action="store_true")
    flag.add_argument("--write",action="store_true")
    args=ap.parse_args()
    ans=compute(json.loads((HERE/"inputs.json").read_bytes()))
    path=HERE/"results.json"
    if args.write:
        with path.open("w",encoding="utf8") as target:
            json.dump(ans,target,indent=2,allow_nan=False)
            target.write("\n")
    else:
        compare(ans,json.loads(path.read_bytes()))
        print("3026: common support, competing bosonic and Pauli-blocked ports, Duhamel bound verified")
