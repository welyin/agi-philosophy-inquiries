"""A cyclic real shear converts a pair of conjugate dark records into opposite work."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
A=json.loads((HERE.parent/"3578"/"results.json").read_text(encoding="utf8"))["selected_spacing_in_s"]
DIR=np.array([[1.,0.],[.5,math.sqrt(3)/2],[-.5,math.sqrt(3)/2]])
STRAIN=.04
RAMP=.4
CELLS=144


def coefficients(v):
    a,b=v
    u=math.hypot(a,b)
    mat=math.cosh(u)*np.eye(2)+(math.sinh(u)/u if u else 1)*np.array([[a,b],[b,-a]])
    r=A*np.linalg.norm(DIR@mat,axis=1)
    return r*np.exp((1-r*r)/2)


def blocks(strain,difference):
    g=coefficients(strain)
    h=np.zeros((4,4))
    h[0,1:]=h[1:,0]=difference*g
    bare=np.diag([0.]+[1.]*6)
    bare[0,1:]=bare[1:,0]=np.tile(g,2)
    return h,bare


def propagate(h,v,t):
    e,b=np.linalg.eigh(h)
    return b@(np.exp(-1j*t*e)[:,None]*(b.T@v))


def energies(v,h):
    return np.sum(v.conj()*(h@v),axis=0).real


def measure(indices,steps,one_axis=False):
    th1,th2=np.array(indices)*2*math.pi/12
    phase=np.array([th1,th2,th2-th1])
    diff=2*abs(np.sin(phase/2))
    v0=np.zeros(2)
    v1=np.array([STRAIN,0.])
    v2=STRAIN*np.array([math.cos(2*math.pi/3),math.sin(2*math.pi/3)]) if not one_axis else v1
    h0,base0=blocks(v0,diff)
    bright=h0[0,1:].copy()
    scale=np.linalg.norm(bright)
    bright/=scale
    e1=np.array([1.,0.,0.])-bright[0]*bright
    e1/=np.linalg.norm(e1)
    e2=np.cross(bright,e1)
    states=np.zeros((4,3),complex)
    states[1:,0]=(e1+1j*e2)/math.sqrt(2)
    states[1:,1]=states[1:,0].conj()
    states[1:,2]=e1
    assert np.linalg.norm(h0@states)<1e-14
    levels,basis=np.linalg.eigh(base0)
    core=basis[:,:1].astype(complex)
    ref_h,_=blocks(v1,np.full(3,math.sqrt(3)))
    hold=math.pi/(2*np.linalg.norm(ref_h[0,1:]))
    recipe=((v0,v1,RAMP),(v1,v1,hold),(v1,v2,RAMP),(v2,v2,hold),(v2,v0,RAMP))
    old_h,old_core=h0,base0
    work=np.zeros(3)
    blank=0.
    maximum_node=np.zeros(3)
    for start,end,duration in recipe:
        n=steps if np.any(start!=end) else 1
        for i in range(n):
            r=.5-.5*math.cos(math.pi*(i+.5)/n)
            h,h_core=blocks((1-r)*start+r*end,diff)
            work+=energies(states,h-old_h)
            blank+=energies(core,h_core-old_core)[0]
            states=propagate(h,states,duration/n)
            core=propagate(h_core,core,duration/n)
            maximum_node=np.maximum(maximum_node,abs(states[0])**2)
            assert np.max(abs(abs(states[:,0])**2-abs(states[:,1])**2))<3e-12
            old_h,old_core=h,h_core
    work+=energies(states,h0-old_h)
    blank+=energies(core,base0-old_core)[0]
    assert max(abs(work-energies(states,h0)))<4e-12
    assert abs(blank-(energies(core,base0)[0]-levels[0]))<5e-12
    assert abs(work[0]+work[1])<3e-12 and abs(work[2])<3e-12
    node=states[0]
    edge=bright@states[1:]
    high=abs((node+edge)/math.sqrt(2))**2
    low=abs((node-edge)/math.sqrt(2))**2
    assert max(abs(scale*(high-low)-work))<4e-12
    # Positions are registered in units sqrt(2) ell; the final geometry is the initial one.
    vg=coefficients(v0)[0]**2/scale*(np.sin(phase)@DIR)*A
    if one_axis:
        assert max(abs(work))<4e-12
    return dict(indices=list(indices),hold=hold,ramp=RAMP,unstrained_frequency=scale,
                bare_partner_work_per_cell=blank,
                positive_chirality=dict(node_final=abs(node[0])**2,maximum_sampled_node=maximum_node[0],
                    upper_probability=high[0],lower_probability=low[0],dark_survival=1-high[0]-low[0],
                    work=work[0],total_cyclic_work_including_144_original_partners=work[0]+CELLS*blank,
                    mean_final_transport=(vg*(high[0]-low[0])).tolist()),
                negative_chirality=dict(node_final=abs(node[1])**2,work=work[1],
                    total_cyclic_work_including_144_original_partners=work[1]+CELLS*blank),
                real_dark_control=dict(node_final=abs(node[2])**2,work=work[2]))


def calculate():
    results={}
    for name,k,one in (("corner",(4,-4),False),("off_corner",(4,-3),False),("one_axis",(4,-4),True)):
        first=measure(k,160,one)
        second=measure(k,320,one)
        err=abs(first["positive_chirality"]["work"]-second["positive_chirality"]["work"])
        assert err<4e-9
        results[name]=dict(fine=second,work_step_doubling_difference=err)
    return dict(spacing=A,torus_side=12,uniform_new_store_offset=4,
                shear_amplitude=STRAIN,protocols=results)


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
        assert math.isclose(a,b,rel_tol=3e-7,abs_tol=1e-10),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    path=HERE/"independent_results.json"
    result=calculate()
    if parser.parse_args().check:
        compare(result,json.loads(path.read_text(encoding="utf8")))
        print("3585 conjugate dark records, finite shear cycle, original load and directed transport verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
