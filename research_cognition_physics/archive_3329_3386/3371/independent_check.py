"""Physical port spin counts and oriented closed-surface overlap for the full eight orbitals."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
I=np.eye(2,dtype=complex)
X=np.array([[0,1],[1,0]],complex)
Z=np.diag([1.,-1.])
ALPHA,BETA,DET=.55,.4,2.4


def matrix(k,c,reverse):
    a,b=X,c*X+math.sqrt(1-c*c)*Z
    third=b@a if reverse else a@b
    gates=[1j*a,1j*b,third]
    bridge=np.concatenate([ALPHA*I+BETA*np.exp(-1j*ki)*u for ki,u in zip(k,gates)])
    h=np.zeros((8,8),complex)
    h[2:,2:]=DET*np.eye(6)
    h[2:,:2],h[:2,2:]=bridge,bridge.conj().T
    return h,b


def counts(c,reverse,ensemble,time,polarization):
    rho=(I+polarization*X)/2
    p=np.zeros(4)
    spin=np.zeros(4)
    net_energy=0.
    for k,weight in ensemble:
        h,b=matrix(k,c,reverse)
        en,vec=np.linalg.eigh(h)
        inject=(vec*np.exp(-1j*time*en))@vec.conj().T[:,:2]
        state=inject@rho@inject.conj().T
        net_energy+=weight*np.trace(h@state).real
        for j in range(4):
            port=state[2*j:2*j+2,2*j:2*j+2]
            p[j]+=weight*np.trace(port).real
            spin[j]+=weight*np.trace(b@port).real
    assert abs(sum(p)-1)<1e-12 and abs(net_energy)<1e-12
    return dict(P=p.tolist(),unconditional_B=spin.tolist(),joint_port_Bplus=((p+spin)/2).tolist(),
                detuning_energy=DET*sum(p[1:]),net_energy=net_energy)


def cube(c,reverse,center,grid):
    # Products are <u_j|u_(j+1)> in outward loop order.
    vecs={}
    gaps=[]
    def eigen(index):
        ix=tuple(index)
        if ix not in vecs:
            k=np.array(center)+.25*np.array(ix)/grid
            energies,vec=np.linalg.eigh(matrix(k,c,reverse)[0])
            vecs[ix]=vec[:,0]
            gaps.append(energies[1]-energies[0])
        return vecs[ix]
    flux=0.
    min_link=1.
    for axis in range(3):
        j,l=(axis+1)%3,(axis+2)%3
        for face in (-1,1):
            for v,w in itertools.product(range(-grid,grid),repeat=2):
                base=np.zeros(3,int)
                base[axis],base[j],base[l]=face*grid,v,w
                dy,dz=np.eye(3,dtype=int)[[j,l]]
                square=[eigen(base),eigen(base+dy),eigen(base+dy+dz),eigen(base+dz)]
                links=[np.vdot(u,square[(i+1)%4]) for i,u in enumerate(square)]
                flux+=face*np.angle(np.prod(links))
                min_link=min(min_link,min(abs(z) for z in links))
    return dict(oriented_flux_over_2pi=flux/(2*np.pi), minimum_neighbor_overlap=min_link,
                smallest_direct_gap_on_mesh=min(gaps))


def compute():
    mom=np.array([0.,0.,np.pi/2])
    packet=[]
    for idx in itertools.product((-1,0,1),repeat=3):
        weight=math.prod(.5 if j==0 else .25 for j in idx)
        packet.append((mom+np.pi/16*np.array(idx),weight))
    result={}
    for c in [0.,.3]:
        lam=3*(ALPHA**2+BETA**2)+2*ALPHA*BETA*c
        t0=np.pi/math.sqrt(DET**2+4*lam)
        out={"k_zero_calibration_time":t0}
        for label,reverse in [("AB",False),("BA",True)]:
            held=counts(c,reverse,[([0,0,0],1.)],t0,1.)
            amp=ALPHA+BETA*c
            rot=BETA*math.sqrt(1-c*c)
            expected=(c*(amp*amp-rot*rot)+(1 if reverse else -1)*2*math.sqrt(1-c*c)*amp*rot)/(lam+DET**2/4)
            assert abs(held["unconditional_B"][3]-expected)<2e-12
            packet_result=counts(c,reverse,packet,4*t0,.8)
            out[label]=dict(zero_momentum=held,finite_packet=packet_result,
                            cube_origin=cube(c,reverse,[0,0,0],4),cube_pi_x=cube(c,reverse,[np.pi,0,0],4))
        for k,_ in packet:
            aa=np.linalg.eigvalsh(matrix(k,c,False)[0])
            bb=np.linalg.eigvalsh(matrix(k,c,True)[0])
            assert np.max(abs(aa-bb))<2e-13
        contrast=out["BA"]["finite_packet"]["joint_port_Bplus"][0]-out["AB"]["finite_packet"]["joint_port_Bplus"][0]
        out["finite_packet_park_Bplus_BA_minus_AB"]=contrast
        result[str(c)]=out
    return dict(inputs=dict(alpha=ALPHA,beta=BETA,detuning=DET,packet_L=32,packet_center=mom.tolist(),
                            packet_initial_A_polarization=.8,packet_time_in_t0=4,
                            cube_halfwidth=.25,cube_intervals_per_edge=8),runs=result)


def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            check(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for u,v in zip(a,b):
            check(u,v)
    else:
        assert math.isclose(a,b,rel_tol=1e-7,abs_tol=5e-10),(a,b)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    data=compute()
    dest=HERE/"independent_results.json"
    if args.check:
        check(data,json.loads(dest.read_text(encoding="utf-8")))
        print("3371 full eight-orbital spin-port counts and two oriented fluxes passed")
    else:
        dest.write_text(json.dumps(data,allow_nan=False,indent=2)+"\n",encoding="utf-8")
