"""Two charged channels, one electric field and an independent pair-stress spectrum."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def decode(v,gap,screen):
    matrix=np.array([[1.,1.],1/v**2])
    weights=np.linalg.solve(matrix,np.array([gap,screen]))
    assert min(weights)>0
    return np.sqrt(weights)


def spectrum(k,v,u):
    eig,basis=np.linalg.eigh(np.diag((k*v)**2)+np.outer(u,u))
    freq=np.sqrt(eig)
    z=(basis.T@u)**2/(2*freq)
    weights=np.array([4*z[0]**2,8*np.prod(z),4*z[1]**2])
    contrast=(v[0]**2-v[1]**2)**2
    mixed=2*np.prod(u)**2*k**4*contrast/(np.prod(freq)*(eig[1]-eig[0])**2)
    np.testing.assert_allclose(mixed,weights[1],atol=1e-13)
    np.testing.assert_allclose(weights[1]**2,4*weights[0]*weights[2],atol=1e-12)
    return freq,basis,z,weights


def propagation(k,v,u,drive,target,N,zero=False):
    if zero:
        field=np.array([[u@u]])
        kinetic=np.zeros((1,1))
    else:
        field=np.outer(u,u)
        kinetic=np.diag((k*v)**2)
    eig,O=np.linalg.eigh(kinetic+field)
    w=np.sqrt(eig)
    dim=len(w)
    M=np.eye(2*dim)
    T=drive["duration"]
    dt=T/N
    for i in range(N):
        t=(i+.5)*dt
        strain=drive["amplitude"]*math.sin(math.pi*t/T)**2*math.cos(target*t)
        a=math.exp(strain)
        vals,b=np.linalg.eigh(kinetic/a**2+field)
        W=np.sqrt(vals)
        C=(b*np.cos(W*dt))@b.T
        X=(b*(np.sin(W*dt)/(a*W)))@b.T
        Y=(b*(-a*W*np.sin(W*dt)))@b.T
        M=np.block([[C,X],[Y,C]])@M
    identity=np.eye(dim); zeros=np.zeros_like(identity)
    J=np.block([[zeros,identity],[-identity,zeros]])
    np.testing.assert_allclose(M.T@J@M,J,atol=2e-11)
    # Initial/final physical frequencies coincide; X,P normalized to the same vacuum.
    R=np.zeros_like(M)
    R[:dim,:dim]=np.diag(np.sqrt(w))@O.T
    R[dim:,dim:]=np.diag(1/np.sqrt(w))@O.T
    S=R@M@np.linalg.inv(R)
    A,B,C,D=S[:dim,:dim],S[:dim,dim:],S[dim:,:dim],S[dim:,dim:]
    U=(A+D+1j*(C-B))/2
    V=(A-D+1j*(C+B))/2
    np.testing.assert_allclose(U@U.conj().T-V@V.conj().T,identity,atol=2e-11)
    copies=1 if zero else 2
    p0=float(abs(np.linalg.det(U))**(-copies))
    work=copies*float(w@np.sum(abs(V)**2,axis=1))
    mixed=0.
    if not zero:
        Z=np.linalg.solve(U.conj().T,V.T)
        np.testing.assert_allclose(Z,Z.T,atol=2e-11)
        mixed=float(p0*(abs(Z[0,1])**2+abs(Z[1,0])**2))
    return dict(vacuum_probability=p0,exclusive_mixed_pair_here=mixed,mean_delivered_energy=work)


def divided_bound(x,freq,eps):
    coefficients=[1/math.prod(x[i]-np.delete(x,i)) for i in range(3)]
    boxes=[]
    for lo,hi in freq:
        boxes.append([((hi-eps)**2-(lo+eps)**2)**2,((hi+eps)**2-(lo-eps)**2)**2])
    return [sum(c*row[(end if c>0 else 1-end)] for c,row in zip(coefficients,boxes)) for end in (0,1)]


def run(cfg):
    v=np.array(cfg["velocities"]);L=cfg["length"]
    u=decode(v,cfg["charged_gap_squared"],cfg["static_screening_squared"])
    rows={};fr=[];kx=[]
    for n in cfg["harmonics"]:
        k=2*math.pi*n/L
        w,_,z,weights=spectrum(k,v,u)
        rows[str(n)]=dict(roots=w.tolist(),electric_one_quantum_weight=z.tolist(),
                          strain_pair_weights=weights.tolist(),mixed_frequency=float(sum(w)))
        fr.append(w);kx.append(k*k)
    curvature=divided_bound(np.array(kx),fr,cfg["frequency_halfwidth"])
    assert 0<curvature[0]<(v[0]**2-v[1]**2)**2<curvature[1]
    drive=cfg["drive"];target=drive["target_harmonic"];freq=rows[str(target)]["mixed_frequency"]
    iteration=[]
    for N in drive["meshes"]:
        sector=[propagation(0,v,u,drive,freq,N,zero=True)]
        sector.extend(propagation(2*math.pi*n/L,v,u,drive,freq,N) for n in cfg["harmonics"])
        pr=sector[target]["exclusive_mixed_pair_here"]
        allquiet=math.prod(a["vacuum_probability"] for i,a in enumerate(sector) if i!=target)
        iteration.append(dict(segments=N,mixed_pair_and_all_other_modes_quiet=pr*allquiet,
                         mean_source_work=sum(a["mean_delivered_energy"] for a in sector),sectors=sector))
    for key in ("mixed_pair_and_all_other_modes_quiet","mean_source_work"):
        assert abs(iteration[-1][key]-iteration[-2][key])<.00008
    # Equal clock speeds annihilate the mixed line identically; same IR slopes can be mimicked at unequal speeds.
    eqpow=cfg["charged_gap_squared"]/2
    slopes=np.array([v@v/2]*2)
    near1=spectrum(2*math.pi/L,v,np.sqrt([eqpow,eqpow]))[3][1]
    nullweight=spectrum(2*math.pi/L,np.ones(2),u)[3][1]
    assert near1>1e-4 and nullweight<1e-24
    return dict(squared_charge_amplitudes=(u*u/v).tolist(),harmonics=rows,
                velocity_contrast_squared_bound=curvature,exact_contrast=(v[0]**2-v[1]**2)**2,
                equal_charge_weight_IR_slopes=slopes.tolist(),equal_weight_mixed_line=near1,
                same_speed_mixed_line=nullweight,drive_runs=iteration)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for i,j in zip(a,b):
            compare(i,j)
    else:
        np.testing.assert_allclose(a,b,rtol=3e-8,atol=4e-11)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--write",action="store_true")
    group.add_argument("--check",action="store_true")
    args=ap.parse_args()
    out=run(json.loads((HERE/"inputs.json").read_bytes()))
    f=HERE/"results.json"
    if args.write:
        with f.open("x",encoding="utf8") as stream:
            stream.write(json.dumps(out,indent=2,allow_nan=False)+"\n")
    else:
        compare(out,json.loads(f.read_bytes()))
        print("3029: screened charges, two bands, finite curvature, squeezed-pair work verified")
