"""Compare moving sources by oscillator supertraces and by an actual delayed bridge work."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PAULI = [np.array([[0,1],[1,0]],complex), np.array([[0,-1j],[1j,0]]),
         np.diag([1.,-1.])]
VELOCITIES = {"A":[.5,-.5,.5,-.5], "B":[math.sqrt(.5),-math.sqrt(.5),0.,0.]}
EPSILON, OFFSET, TAU, FAR = .125, 4., .5, 80.


def sphere_clock(t):
    state = np.array([1.,0.])
    def rhs(z):
        return np.array([z[1], -2*z[0]**3])
    h = t/100
    for _ in range(100):
        k1 = rhs(state)
        k2 = rhs(state+h*k1/2)
        k3 = rhs(state+h*k2/2)
        k4 = rhs(state+h*k3)
        state += h*(k1+2*k2+2*k3+k4)/6
    return state


def source(t, speeds):
    x = np.zeros((9,6,6), complex)
    vel = np.zeros_like(x)
    q, dq = sphere_clock(t)
    for i,s in enumerate(PAULI):
        x[i,:2,:2] = q*s/2
        vel[i,:2,:2] = dq*s/2
    x[4,2:,2:] = np.diag(np.array([-3.,-1.,1.,3.])+t*np.array(speeds))
    vel[4,2:,2:] = np.diag(speeds)
    return x, vel


def comm(a,b):
    return a@b-b@a


def potential(x):
    return sum(float(np.vdot(c,c).real)/2 for i,a in enumerate(x) for b in x[:i]
               for c in [comm(a,b)])


def gamma9():
    def tensor(factors):
        a = np.eye(1)
        for b in factors:
            a = np.kron(a,b)
        return a
    gammas=[]
    for k in range(4):
        for p in PAULI[:2]:
            gammas.append(tensor([PAULI[2]]*k+[p]+[np.eye(2)]*(3-k)))
    gammas.append(tensor([PAULI[2]]*4))
    return gammas


def full_supertrace(x, vel):
    # KK oscillator mass insertions, hep-th/9711078 p. 10. Ghost insertion vanishes.
    n = x.shape[1]
    bos = np.zeros((10*n,10*n),complex)
    ferm = np.zeros((16*n,16*n),complex)
    gamma = gamma9()
    for i,(m,v) in enumerate(zip(x,vel)):
        sub = slice((i+1)*n,(i+2)*n)
        bos[:n,sub] = -2*v
        bos[sub,:n] = 2*v
        ferm += np.kron(gamma[i],1j*v)
        for j,p in enumerate(x[:i]):
            c = comm(m,p)
            other = slice((j+1)*n,(j+2)*n)
            bos[sub,other] = 2*c
            bos[other,sub] = -2*c
            ferm += np.kron(gamma[i]@gamma[j],c)
    def traces(a):
        a2 = a@a
        return [float(np.trace(a2).real),float(np.sum(a2*a2.T).real)]
    b2,b4 = traces(bos)
    f2,f4 = traces(ferm)
    assert abs(b2-f2/2)<1e-11
    return {"bosonic_fourth":b4,"fermionic_fourth":f4,"W":b4-f4/2}


def loaded_work(x, v, offset, axes):
    base = np.zeros((9,7,7), complex)
    base[:,:6,:6] = x
    base[4,6,6] = offset
    loaded = base.copy()
    for axis, phase in axes:
        column = EPSILON*phase*v
        loaded[axis,:6,6] += column
        loaded[axis,6,:6] += column.conj()
    return potential(loaded)-potential(base)


def electric_read(x,v):
    minus = loaded_work(x,v,-OFFSET,[(5,1.)])
    plus = loaded_work(x,v,OFFSET,[(5,1.)])
    return minus-plus


def one_case(speeds):
    phases=[]
    chosen = np.array([1,0,1,0,0,0],complex)/math.sqrt(2)
    reads=[]
    for t in (0.,TAU):
        x, vel = source(t,speeds)
        e = potential(x)+np.vdot(vel,vel).real/2
        gauss = np.linalg.norm(sum(comm(a,v) for a,v in zip(x,vel)))
        assert abs(e-1.25)<1e-9 and gauss<1e-13
        st = full_supertrace(x,vel)
        assert abs(st["W"]-(15+24*sum(v**4 for v in speeds)))<1e-8
        work = [loaded_work(x,chosen,OFFSET,[(0,1),(1,sign*1j)]) for sign in (1,-1)]
        f12 = 1j*comm(x[0],x[1])
        assert abs(work[0]-work[1]-6*EPSILON**2*np.vdot(chosen,f12@chosen).real)<1e-12
        reads.append(np.array([electric_read(x,v) for v in np.eye(6)[2:]]))
        phases.append({"time":t,"source_energy":e,"gauss_residual":float(gauss),
                       "common_plane_signed_work":work[0]-work[1],"chiral_work_pair":work,
                       "oscillator_supertrace":st})
    difference = reads[1]-reads[0]
    inferred = difference/(4*EPSILON**2*OFFSET*TAU)
    assert np.allclose(inferred, speeds, atol=1e-12)
    fourth = 24*sum(inferred**4)
    w = phases[0]["oscillator_supertrace"]["W"]
    return {"snapshots":phases, "delayed_work_double_differences":difference.tolist(),
            "velocity_from_work":inferred.tolist(),"cloud_W_from_delayed_work":fourth,
            "far_potential_leading":-5*w/(128*FAR**7),
            "far_radial_force_leading":-35*w/(128*FAR**8)}


def equal(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(equal(v,w) for v,w in zip(a,b))
    return math.isclose(a,b,rel_tol=3e-10,abs_tol=1e-25)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    data={label:one_case(v) for label,v in VELOCITIES.items()}
    a,b=data["A"],data["B"]
    assert np.allclose(a["snapshots"][0]["chiral_work_pair"],b["snapshots"][0]["chiral_work_pair"])
    data["far_ratio_B_over_A"]=b["far_radial_force_leading"]/a["far_radial_force_leading"]
    assert abs(data["far_ratio_B_over_A"]-9/7)<1e-13
    path=HERE/"independent_results.json"
    if p.parse_args().check:
        assert equal(data,json.loads(path.read_bytes()))
    else:
        path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("3336 two on-shell clouds, oscillator supertraces and four delayed work readings verified")
