"""Matrix transmission delay and real first-arrival polarization on a reciprocal line."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
I=np.eye(2)
O=np.zeros((2,2))
W=np.block([[I,I],[I,-I]])/np.sqrt(2)
J=np.array([[0.,-1.],[1.,0.]])


def section(angle):
    c,s=np.cos(angle),np.sin(angle)
    rot=np.array([[c,-s],[s,c]])
    return rot@np.diag([2.,.5])@rot.T


def scatter(impedances,w):
    transfer=np.eye(4,dtype=complex)
    for impedance in impedances:
        gen=np.block([[O,np.linalg.inv(impedance)],[impedance,O]])
        transfer=(np.cos(w)*np.eye(4)+1j*np.sin(w)*gen)@transfer
    c=W.T@transfer@W
    reflection=-np.linalg.solve(c[2:,2:],c[2:,:2])
    transmission=c[:2,:2]+c[:2,2:]@reflection
    np.testing.assert_allclose(transmission.conj().T@transmission+
                               reflection.conj().T@reflection,I,atol=1e-13)
    return transmission,reflection


def pulses(layers,ticks):
    # Incident/output amplitudes are physical velocities. A step between
    # neighboring interfaces takes exactly one unit of calibrated time.
    impedances=[I,*layers,I]
    count=len(impedances)-1
    a=np.zeros((count,2,2))
    b=np.zeros_like(a)
    a[0]=I
    transmitted=[]
    reflected=[]
    for _ in range(ticks):
        new_a=np.zeros_like(a)
        new_b=np.zeros_like(b)
        for j in range(count):
            l,r=impedances[j:j+2]
            u=2*np.linalg.solve(l+r,l@a[j]+r@b[j])
            left=u-a[j]
            right=u-b[j]
            if j:
                new_b[j-1]=left
            else:
                reflected.append(left)
            if j<count-1:
                new_a[j+1]=right
            else:
                transmitted.append(right)
        a,b=new_a,new_b
    return np.array(transmitted),np.array(reflected)


def read(t):
    out=t[:,0]
    return dict(x_energy=abs(out[0])**2,y_energy=abs(out[1])**2,
                balanced_diagonal_readout=2*np.real(out[0].conj()*out[1]))


def compute():
    layers=[section(x) for x in (0,np.pi/3,2*np.pi/3)]
    delays=sum((z+np.linalg.inv(z))/2 for z in layers)
    first_r=sum((z-np.linalg.inv(z))/2 for z in layers)
    np.testing.assert_allclose(delays,3.75*I,atol=1e-15)
    np.testing.assert_allclose(first_r,0,atol=1e-15)
    order_difference=np.sqrt(3)*(.75**2)
    t1,_=scatter(layers,1e-4)
    t2,_=scatter(layers[::-1],1e-4)
    np.testing.assert_allclose((t1-t2).real/1e-8,order_difference*J,atol=5e-7)
    data=[]
    for stack in (layers,layers[::-1]):
        trans,refl=pulses(stack,240)
        np.testing.assert_allclose(trans[:3],0)
        np.testing.assert_allclose(trans[4],0)
        outgoing=trans.transpose(0,2,1)@trans+refl.transpose(0,2,1)@refl
        np.testing.assert_allclose(outgoing.sum(axis=0),I,atol=2e-13)
        data.append(dict(first_time=3,first_arrival_matrix=trans[3].tolist(),
                         first=read(trans[3]),next_echo=read(trans[5]),
                         stationary=[],first_front_singular_values=np.linalg.svd(trans[3],compute_uv=False).tolist()))
        for w in (.04,.24,.53):
            t,r=scatter(stack,w)
            ph=np.exp(1j*w*np.arange(len(trans)))
            np.testing.assert_allclose(np.einsum('j,jab->ab',ph,trans),t,atol=1e-13)
            np.testing.assert_allclose(np.einsum('j,jab->ab',ph,refl),r,atol=1e-13)
            tr,rr=scatter(stack[::-1],w)
            np.testing.assert_allclose(tr,t.T,atol=1e-13)
            data[-1]["stationary"].append(dict(omega=w,**read(t),
                 x_reflected_energy=np.sum(abs(r[:,0])**2),
                 principal_det_phase_over_2w=np.angle(np.linalg.det(t))/(2*w)))
    return dict(lead_impedance=I.tolist(),principal_impedances=[2,.5],
                axis_angles_degrees=[0,60,120],segment_time=1,
                first_transmission_delay=delays.tolist(),all_reflection_slopes=first_r.tolist(),
                trace_excess=np.trace(delays)-6,order_antisymmetric_coefficient=order_difference,
                forward_and_reverse_stacks=data)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list) and a and isinstance(a[0],dict):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        np.testing.assert_allclose(a,b,atol=2e-10,rtol=1e-9)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=compute()
    out=HERE/"independent_results.json"
    if parser.parse_args().check:
        compare(result,json.loads(out.read_bytes()))
        print("3629 independent OK")
    else:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
