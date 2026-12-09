"""Gauge-link impulse and unsymmetrized noise in a folded, occupied copy."""
import argparse
import itertools
import json
import math
from pathlib import Path
import numpy as np


HERE=Path(__file__).resolve().parent
I=np.eye(2)
X=np.array([[0.,1.],[1.,0.]])
Y=np.array([[0.,-1j],[1j,0.]])
Z=np.diag([1.,-1.])
def kron(a,b,c):
    return np.kron(np.kron(a,b),c)
ALPHA=[kron(X,I,I),kron(Z,X,I),kron(Z,Z,X)]
MASS=kron(Z,Z,Z)
COPY=kron(X,Y,I)
P=(np.eye(8)+COPY)/2
ZSEW=[kron(Z,I,I),kron(I,Z,I),kron(I,I,Z)]
IDENT=np.eye(8)
MASSES=np.linalg.eigvalsh(np.diag(np.ones(3),1)+np.diag(np.ones(3),-1))


def vertex(n, q, axis, size, theta):
    """Both ground spinors use the parity convention e^{ik·physical_site}."""
    target=(n+q+size//4)%(size//2)-size//4
    wraps=(n+q-target)//(size//2)
    sewing=IDENT
    for i in range(3):
        if wraps[i]%2:
            sewing=sewing@ZSEW[i]
    k0=2*np.pi*n[axis]/size[axis]
    momentum=2*np.pi*q[axis]/size[axis]
    mid=k0+momentum/2
    v=2*(np.cos(theta)*np.cos(mid)-np.sin(theta)*(1+2*np.cos(momentum))*np.cos(3*mid))
    return target, v*sewing@ALPHA[axis]


def propagators(n,size,theta,t):
    k=2*np.pi*n/size
    f=2*(np.cos(theta)*np.sin(k)-np.sin(theta)*np.sin(3*k))
    space=sum(v*mat for v,mat in zip(f,ALPHA))
    e=np.sqrt(f@f+MASSES**2)
    h=space+MASSES[:,None,None]*MASS
    return np.cos(t*e)[:,None,None]*IDENT-1j*(np.sin(t*e)/e)[:,None,None]*h


def grid(size):
    return itertools.product(*(range(-int(l//4),int(l//4)) for l in size))


def resolved(n,size,theta,mass):
    k=2*np.pi*n/size
    f=2*(np.cos(theta)*np.sin(k)-np.sin(theta)*np.sin(3*k))
    magnitude=np.sqrt(f@f+mass**2)
    h=sum(v*op for v,op in zip(f,ALPHA))+mass*MASS
    return [(-magnitude,(IDENT-h/magnitude)/2),(magnitude,(IDENT+h/magnitude)/2)]


def active_pair(params,prior,theta):
    size=np.array(prior["box"])
    center=np.array(prior["quasimomentum_index"])
    mass=prior["mass"]
    label=(IDENT+1j*ALPHA[1]@ALPHA[2])/2
    (_,low),(_,high)=resolved(center,size,theta,mass)
    change=(IDENT-P)@label@low-P@label@high
    assert np.allclose(np.linalg.eigvalsh(change),[-1,0,0,0,0,0,0,1])
    zeros=np.zeros((8,8),complex)
    output=[]
    for indices in params["large_box_source_indices"]:
        q=np.array(indices)
        earlier=(center-q+size//4)%(size//2)-size//4
        spectrum=np.zeros(len(params["frequency_points"]),complex)
        z=np.array(params["frequency_points"])+1j*params["frequency_broadening"]
        off=np.array([1,1,0])*size//2
        bragg_pair=0j
        for n in (center,earlier):
            target,j=vertex(n,q,1,size,theta)
            before=change if np.array_equal(n,center) else zeros
            after=change if np.array_equal(target,center) else zeros
            comm=j@before-after@j
            cross=vertex(n,q+off,0,size,theta)[1]
            for e,p1 in resolved(n,size,theta,mass):
                for ep,p2 in resolved(target,size,theta,mass):
                    spectrum+=np.trace(p1@j.conj().T@p2@comm)/(z+e-ep)
                    bragg_pair+=-1j*np.exp(.4j*(e-ep))*np.trace(p1@cross.conj().T@p2@comm)
        spectrum/=np.prod(size)
        bragg_sea=0j
        for idx in grid(size):
            n=np.array(idx)
            target,j=vertex(n,q,1,size,theta)
            comm=j@P-P@j
            if np.max(abs(comm))<1e-13:
                continue
            cross=vertex(n,q+off,0,size,theta)[1]
            u1=propagators(n,size,theta,.4)
            u2=propagators(target,size,theta,.4)
            bragg_sea+=-1j*np.vdot(cross,np.sum(u2@comm@u1.conj().transpose(0,2,1),axis=0))
        bragg_total=(bragg_sea+bragg_pair)/np.prod(size)
        output.append({"q_index":indices,"retarded_per_site_re_im":[[v.real,v.imag] for v in spectrum],
                       "whole_original_state_bragg_at_t_0_4_re_im":[bragg_total.real,bragg_total.imag]})
    return output


def spatial_check(theta):
    """Differentiate the real compact links on a 4-cube without folding the probe."""
    l=4
    sites=np.array(list(itertools.product(range(l),repeat=3)))
    size=np.repeat(l,3)
    parity=sites%2
    # Physical-site phase; these columns represent the preparation, not the probe.
    frames=[]
    for idx in grid(size):
        phase=np.exp(2j*np.pi*(sites@idx)/l)/np.sqrt(len(sites)/8)
        a=parity@np.array([4,2,1])
        frames.append(phase[:,None]*np.eye(8)[a])
    prep=sum(frame@P@frame.conj().T for frame in frames)
    def hopping(A):
        h=np.zeros((l**3,l**3),complex)
        for ix,n in enumerate(sites):
            for j in range(3):
                direction=np.eye(3,dtype=int)[j]
                stagger=(-1)**int(np.sum(n[:j]))
                for length,weight in ((1,np.cos(theta)),(3,-np.sin(theta))):
                    dest=np.ravel_multi_index(tuple((n+length*direction)%l),(l,)*3)
                    phase=sum(A[tuple((n+s*direction)%l)+(j,)] for s in range(length))
                    amp=-1j*weight*stagger*np.exp(1j*phase)
                    h[ix,dest]+=amp
                    h[dest,ix]+=amp.conjugate()
        return h
    def quadratures(q,j):
        arg=2*np.pi*((sites@q)+q[j]/2)/l
        out=0j
        for pref,profile in [(1,np.cos(arg)),(1j,np.sin(arg))]:
            a=np.zeros((l,l,l,3))
            a[:,:,:,j]=profile.reshape((l,l,l))*1e-5
            out+=pref*(hopping(a)-hopping(-a))/(2e-5)
        return out
    source=np.array([1,0,0])
    receiver=source+np.array([2,2,0])
    a=quadratures(source,1)
    b=quadratures(receiver,0)
    bare=hopping(np.zeros((l,l,l,3)))
    stagger=np.diag((-1)**np.sum(sites,axis=1))
    comm=a@prep-prep@a
    response=0j
    for m in MASSES:
        e,v=np.linalg.eigh(bare+m*stagger)
        evolution=(v*np.exp(-.4j*e))@v.conj().T
        response+=-1j*np.vdot(b,evolution@comm@evolution.conj().T)/len(sites)
    folded,_,off=scan(size,theta,source,1,[.4])
    reference=folded[0,0,off.index((1,1,0))]
    assert abs(reference-response)<5e-9
    return {"physical_links_re_im":[response.real,response.imag],"folded_re_im":[reference.real,reference.imag]}


def released_packet(params,prior):
    """Equal-time impulse on the actual initial matter x rotor state from 3414."""
    size=np.array(prior["box"])
    center=np.array(prior["quasimomentum_index"])
    initial_angle=prior["initial_center"]
    (_,lo),(_,hi)=resolved(center,size,initial_angle,prior["mass"])
    label=(IDENT+1j*ALPHA[1]@ALPHA[2])/2
    change=(IDENT-P)@label@lo-P@label@hi
    q=np.array(params["large_box_source_indices"][0])
    detector=q+np.array([1,1,0])*size//2
    def expectation(theta):
        noise=0.
        bracket=0j
        for idx in grid(size):
            n=np.array(idx)
            target,j=vertex(n,q,1,size,theta)
            before=P+change if np.array_equal(n,center) else P
            after=P+change if np.array_equal(target,center) else P
            comm=j@before-after@j
            if np.max(abs(comm)) < 1e-13:
                continue
            b=vertex(n,detector,0,size,theta)[1]
            # First add all four baseline flavors, then replace the tagged flavor.
            base_comm=j@P-P@j
            bracket+=-1j*np.vdot(b,3*base_comm+comm)
            leak=(IDENT-after)@j@before
            base_leak=(IDENT-P)@j@P
            noise+=np.vdot(leak,leak).real+3*np.vdot(base_leak,base_leak).real
        return np.array([bracket.real,noise])/np.prod(size)
    aa=expectation(0.)
    bb=expectation(np.pi/2)
    ab=2*expectation(np.pi/4)-aa-bb
    angular=prior["angular_box"][1]*np.arange(1,145)/145
    probability=np.exp(-.5*((angular-initial_angle)/prior["initial_rms_width"])**2)
    probability/=probability.sum()
    cs=np.cos(angular)
    sn=np.sin(angular)
    value=aa*(probability@cs**2)+bb*(probability@sn**2)+ab*(probability@(cs*sn))
    return {"bragg_current_impulse_at_zero_plus_per_site":value[0],
            "positive_inclusive_noise_per_site":value[1]}


def scan(size,theta,src,axis,times):
    volume=int(np.prod(size))
    offsets=list(itertools.product((0,1),repeat=3))
    response=np.zeros((len(times),3,len(offsets)),complex)
    noise=0.
    for idx in grid(size):
        n=np.array(idx)
        target,incoming=vertex(n,src,axis,size,theta)
        leak=(IDENT-P)@incoming@P
        noise+=4*np.vdot(leak,leak).real
        comm=incoming@P-P@incoming
        if np.max(abs(comm))<1e-13:
            continue
        receivers=np.stack([[vertex(n,src+np.array(g)*size//2,j,size,theta)[1]
                             for g in offsets] for j in range(3)])
        for it,t in enumerate(times):
            u1=propagators(n,size,theta,t)
            u2=propagators(target,size,theta,t)
            evolve=np.sum(u2@comm@u1.conj().transpose(0,2,1),axis=0)
            response[it]+=-1j*np.einsum("jgab,ab->jg",receivers.conj(),evolve)
    return response/volume,noise/volume,offsets


def results(params,prior):
    size=np.array(params["nearby_probe_box"])
    theta=prior["theta_selected"]
    q=np.array(params["source_q_index"])
    axis=params["source_axis"]
    times=params["times"]
    ret,noise,offsets=scan(size,theta,q,axis,times)
    qz=q[[2,1,0]]
    _,noise_z,_=scan(size,theta,qz,axis,times[:1])
    predicted=4*(np.cos(theta)**2+9*np.sin(theta)**2)*2*abs(q[0])/size[0]
    assert math.isclose(noise,predicted,rel_tol=1e-12) and noise_z<1e-15
    assert np.max(abs(ret[:,:,0]))<1e-12
    candidate=np.max(np.abs(ret),axis=0)
    j,g=np.unravel_index(np.argmax(candidate),candidate.shape)
    out_q=2*np.pi*(q+np.array(offsets[g])*size//2)/size
    transverse=np.array([np.sin(out_q[1]/2),-np.sin(out_q[0]/2),0.])
    transverse/=np.linalg.norm(transverse)
    projected=ret[:,:,g]@transverse
    frequency=np.array(params["frequency_points"])+1j*params["frequency_broadening"]
    bragg=np.zeros_like(frequency)
    same_frequency=np.zeros_like(frequency)
    spectral_bins=np.zeros((2,3))
    for idx in grid(size):
        n=np.array(idx)
        target,vertex_in=vertex(n,q,axis,size,theta)
        comm=vertex_in@P-P@vertex_in
        if np.max(abs(comm))<1e-13:
            continue
        output=vertex(n,q+np.array(offsets[g])*size//2,j,size,theta)[1]
        for m in MASSES:
            for e,p1 in resolved(n,size,theta,m):
                for ep,p2 in resolved(target,size,theta,m):
                    bragg+=np.trace(p1@output.conj().T@p2@comm)/(frequency+e-ep)
                    same_frequency+=np.trace(p1@vertex_in.conj().T@p2@comm)/(frequency+e-ep)
                    line=np.trace(p1@P@vertex_in.conj().T@p2@(IDENT-P)@vertex_in).real
                    region=int(np.searchsorted([1.,3.],abs(ep-e),side="right"))
                    spectral_bins[int(ep>=e),region]+=line
    assert max(abs(same_frequency))<1e-11
    spectral_bins/=np.prod(size)
    assert abs(spectral_bins.sum()-noise)<1e-12
    assert np.max(abs(spectral_bins[0]-spectral_bins[1]))<1e-12
    return {"theta":theta,"noise_xy_per_site":noise,"independent_closed_noise":predicted,
            "noise_zy_per_site":noise_z,"max_restricted_same_q":float(np.max(abs(ret[:,:,0]))),
            "source_transition_weights_negative_positive_abs_bins_0_1_3_infinity":spectral_bins.tolist(),
            "strongest_retarded_bragg":{"receiver_axis":int(j),"fold_offset":list(offsets[g]),
                "values_re_im":[[float(v.real),float(v.imag)] for v in ret[:,j,g]],
                "transverse_output_re_im":[[v.real,v.imag] for v in projected],
                "frequency_re_im":[[v.real,v.imag] for v in bragg/np.prod(size)]},
            "one_pair_same_q_in_original_box":active_pair(params,prior,theta),
            "original_quantum_rotor_and_active_pair_at_release":released_packet(params,prior),
            "independent_real_space_check":spatial_check(theta)}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=2e-11,rel_tol=2e-10)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    params=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    prior=json.loads((HERE/params["sea_preparation"]).read_text(encoding="utf8"))
    actual=results(params,prior)
    path=HERE/"results.json"
    if parser.parse_args().check:
        assert same(actual,json.loads(path.read_text(encoding="utf8")))
        print("3416 induced response, directional fluctuations and folded readout verified.")
    else:
        path.write_text(json.dumps(actual,indent=2,allow_nan=False)+"\n",encoding="utf8")
