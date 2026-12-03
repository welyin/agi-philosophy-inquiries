"""Two copies of the calibrated one-stop junction, with one physical carrier."""
import argparse
import hashlib
import json
from math import sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def number(x):
    return round(float(x),9)+0.


def fixed_contact(cfg,flip=False):
    p=cfg["ground_weight"]
    u=np.sqrt([p,1-p])
    v=u*np.array([1,-1 if flip else 1])
    # Basis is 00,10,01,11, so the first stop is the fast tensor index.
    return [-cfg["g"]*np.kron(np.eye(2),np.outer(u,u)),
            -cfg["g"]*np.kron(np.outer(v,v),np.eye(2))]


def modes(total,cfg):
    e=total-cfg["gap"]*np.array([0,1,1,2])
    h=cfg["hop"]
    opened=np.flatnonzero((e>0)&(e<4*h))
    z=np.zeros(4,complex)
    greens=np.zeros(4,complex)
    speed=np.sqrt(e[opened]*(4*h-e[opened]))
    z[opened]=1-e[opened]/(2*h)+1j*speed/(2*h)
    greens[opened]=-1j/speed
    for c in set(range(4))-set(opened):
        disc=sqrt(e[c]*(e[c]-4*h))
        greens[c]=np.sign(e[c]-2*h)/disc
        z[c]=2*h/(2*h-e[c]+np.sign(2*h-e[c])*disc)
    return opened,speed,z,greens


def scattering(total,cfg,flip=False,drop_closed_propagation=False):
    sites=cfg["sites"]
    opened,speed,z,greens=modes(total,cfg)
    size=len(opened)
    f=np.zeros((8,2*size),complex)
    gmat=np.zeros((8,8),complex)
    vmat=np.zeros((8,8),complex)
    potentials=fixed_contact(cfg,flip)
    for a,x in enumerate(sites):
        vmat[4*a:4*a+4,4*a:4*a+4]=potentials[a]
        for b,y in enumerate(sites):
            prop=greens*z**abs(x-y)
            if drop_closed_propagation and a!=b:
                prop=prop.copy()
                prop[list(set(range(4))-set(opened))]=0
            gmat[4*a:4*a+4,4*b:4*b+4]=np.diag(prop)
        for j,c in enumerate(opened):
            f[4*a+c,j]=z[c]**x/sqrt(speed[j])
            f[4*a+c,size+j]=z[c]**(-x)/sqrt(speed[j])
    denom=np.eye(8)-gmat@vmat
    smat=np.eye(2*size)-1j*f.conj().T@vmat@np.linalg.solve(denom,f)
    return smat,denom


def direct_match(total,cfg):
    """Independent recurrence on the physical three sites with exact lead terminations."""
    opened,speed,z,_=modes(total,cfg)
    sites=cfg["sites"]
    n=sites[1]-sites[0]+1
    h=cfg["hop"]
    disc=total-2*h-cfg["gap"]*np.array([0,1,1,2])
    mat=np.kron(np.eye(n),np.diag(disc)).astype(complex)
    for l in range(n-1):
        i,j=slice(4*l,4*l+4),slice(4*l+4,4*l+8)
        mat[i,j]=mat[j,i]=h*np.eye(4)
    edges=[slice(0,4),slice(-4,None)]
    for sl,v in zip(edges,fixed_contact(cfg)):
        mat[sl,sl]+=h*np.diag(z)-v
    result=np.zeros((2*len(opened),2*len(opened)),complex)
    for side,sl in enumerate(edges):
        sign=1-2*side
        for j,c in enumerate(opened):
            inp=np.zeros((n,4),complex)
            inc=z[c]**(sign*sites[side])/sqrt(speed[j])
            inp[side*(n-1),c]=1j*speed[j]*inc
            state=np.linalg.solve(mat,inp.ravel()).reshape(n,4)
            state[side*(n-1),c]-=inc
            for k,x in enumerate(sites):
                outsign=2*k-1
                out=state[k*(n-1),opened]*np.sqrt(speed)/z[opened]**(outsign*x)
                start=(1-k)*len(opened)
                result[start:start+len(opened),side*len(opened)+j]=out
    return result


def readings(s):
    one=s[:,0].reshape(2,3)
    even=(one+s[:,3].reshape(2,3))/sqrt(2)
    rho=one.T@one.conj()
    # Energy measurement/partial trace removes the coherence of 00 with 10/01.
    cross=rho[1,2]
    p0=rho[0,0].real
    symmetry=(one[:,1]+one[:,2])/sqrt(2)
    antisymmetry=(one[:,1]-one[:,2])/sqrt(2)
    odd_out=(even[0]-even[1])/sqrt(2)
    even_out=(even[0]+even[1])/sqrt(2)
    assert abs(odd_out[0])<1e-10 and abs(odd_out[1]+odd_out[2])<1e-10
    return {
        "from_left_direction_by_stop":np.abs(one)**2,
        "from_left_real_coherence":cross.real,"from_left_imag_coherence":cross.imag,
        "from_left_single_excitation":1-p0,"from_left_symmetric_stop":np.vdot(symmetry,symmetry).real,
        "from_left_antisymmetric_stop":np.vdot(antisymmetry,antisymmetry).real,
        "from_left_stop_negativity":(sqrt(p0*p0+4*abs(cross)**2)-p0)/2,
        "two_arm_even_incident_odd_herald":np.vdot(odd_out,odd_out).real,
        "two_arm_even_incident_even_elastic":abs(even_out[0])**2
    }


def calculate(cfg):
    old=json.loads((HERE/cfg["parent_parameters"]).read_bytes())
    assert [old[k] for k in ["hopping","attraction","stop_gap","ground_projection","write_center","write_halfwidth"]]==[cfg[k] for k in ["hop","g","gap","ground_weight","write_energy","halfwidth"]]
    energy=cfg["write_energy"]
    s,_=scattering(energy,cfg)
    np.testing.assert_allclose(s.conj().T@s,np.eye(6),atol=2e-14)
    np.testing.assert_allclose(s,direct_match(energy,cfg),atol=1e-13)
    forward=readings(s)
    s2,_=scattering(energy,cfg,flip=True)
    raw=s2[:,0].reshape(2,3)
    np.testing.assert_allclose(abs(raw)**2,forward["from_left_direction_by_stop"],atol=1e-13)
    flipped_plus=np.sum(abs((raw[:,1]+raw[:,2])/sqrt(2))**2)
    np.testing.assert_allclose(flipped_plus,forward["from_left_antisymmetric_stop"])
    keys=["from_left_single_excitation","from_left_symmetric_stop","two_arm_even_incident_odd_herald"]
    h=cfg["halfwidth"]/cfg["interval_cells"]
    mids=np.linspace(energy-cfg["halfwidth"]+h,energy+cfg["halfwidth"]-h,cfg["interval_cells"])
    vals=[]
    max_inverse=0.
    for center in mids:
        sm,den=scattering(center,cfg)
        mid_inverse=1/min(np.linalg.svd(den,compute_uv=False))
        max_inverse=max(max_inverse,mid_inverse)
        obs=readings(sm)
        vals.append([obs[k] for k in keys])
    # Three dimensionless derivative bounds: ||F||<2, ||F'||<2, ||G'||<3.
    M=max_inverse/(1-3*h*max_inverse)
    padding=2*(8*M+12*M*M)*h+1e-9
    bounds={k:[number(min(v)-padding),number(max(v)+padding)] for k,v in zip(keys,np.array(vals).T)}
    def convert(v):
        return [[number(t) for t in row] for row in v] if isinstance(v,np.ndarray) else number(v)
    return {"center":{k:convert(v) for k,v in forward.items()},
            "one_leg_sign_changed_symmetric_stop":number(flipped_plus),
            "without_remote_closed_channel_single_excitation":number(readings(scattering(energy,cfg,drop_closed_propagation=True)[0])["from_left_single_excitation"]),
            "stop_energy_paid_by_left_packet":number(cfg["gap"]*forward["from_left_single_excitation"]),
            "odd_herald_per_ready_root_before_losses":number(3/8*forward["two_arm_even_incident_odd_herald"]),
            "whole_window_bounds":bounds,"upper_inverse_norm":number(M+1e-9),
            "probability_interval_padding":number(padding)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    values=calculate(json.loads((HERE/"inputs.json").read_bytes()))
    data=(json.dumps(values,indent=2)+"\n").encode()
    target=HERE/"results.json"
    if args.check:
        if target.read_bytes()!=data:
            raise SystemExit("two-center scattering or coherent material readout differs")
    else:
        target.write_bytes(data)
    print("2090 two-stop transit and odd port",hashlib.sha256(data).hexdigest()[:12])
