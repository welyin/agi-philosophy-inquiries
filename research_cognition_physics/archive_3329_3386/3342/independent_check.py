"""Full SU(2) rotor, one active adjoint and its passive conjugate reference."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
JMAX = 50
RATIO = math.sqrt(1e12/8)  # I gamma, original calibrated material
WIDTH = 0.8               # gamma T


def gegenbauer(k,lam,x):
    if k<0:
        return np.zeros_like(x)
    old = np.ones_like(x)
    if k==0:
        return old
    cur = 2*lam*x
    for n in range(1,k):
        old,cur = cur,(2*(n+lam)*x*cur-(n+2*lam-1)*old)/(n+1)
    return cur


def basis(cut,order):
    theta = math.pi*np.arange(1,order+1)/(order+1)
    x,s = np.cos(theta),np.sin(theta)
    weights = 2*s**2/(order+1)
    spins,ells,values,derivatives = [],[],[],[]
    for j in range(cut+1):
        for ell in range(min(2*j,2)+1):
            k = 2*j-ell
            f = s**ell*gegenbauer(k,ell+1,x)
            fp = ell*x/s*f-2*(ell+1)*s**(ell+1)*gegenbauer(k-1,ell+2,x)
            norm = math.sqrt(weights@(f*f))
            spins.append(j)
            ells.append(ell)
            values.append(f/norm)
            derivatives.append(fp/norm)
    a = np.diag([math.sqrt(2),math.sqrt(2)],1)
    spin = np.array([(a+a.T)/2,(a-a.T)/(2j),np.diag([1.,0.,-1.])])
    ident = np.eye(3)
    z = spin[2]
    tensors = np.array([ident,math.sqrt(1.5)*z,(3*z@z-2*ident)/math.sqrt(2)])
    ell = np.array(ells)
    val = np.array(values).T
    diag = np.diagonal(tensors,axis1=1,axis2=2).real
    wave = val[:,:,None]*diag[ell][None,:,:]
    ortho = np.einsum("x,xaC,xbC->ab",weights/3,wave,wave,optimize=True)
    assert np.max(abs(ortho-np.eye(len(spins))))<4e-14
    return theta,weights,np.array(spins),ell,val,np.array(derivatives).T,spin,tensors,wave


def left_correlations(data):
    theta,w,spins,ells,val,der,spin,tensor,_ = data
    cot = 1/np.tan(theta)
    eye = np.eye(3)
    obs = [np.zeros((len(spins),len(spins)),complex) for _ in range(2)]
    for j in range(1,max(spins)+1):
        indices = np.flatnonzero(spins==j)
        for i in indices:
            for k in indices:
                a,b = ells[i],ells[k]
                for axis in range(3):
                    # Left multiplication exp(+i delta sigma_axis/2) changes angle and axis.
                    tangent = (cot[:,None]*(eye[axis]-eye[axis,2]*eye[2])[None,:]
                               -np.cross(eye[axis],eye[2])[None,:])/2
                    ds = np.einsum("xu,umn->xmn",tangent,spin)
                    dtensor = (np.zeros_like(ds) if b==0 else math.sqrt(1.5)*ds if b==1
                               else 3*(ds@spin[2]+spin[2]@ds)/math.sqrt(2))
                    grad = der[:,k,None,None]*eye[axis,2]*tensor[b]/2+val[:,k,None,None]*dtensor
                    for z,matrix in enumerate((spin[axis]@grad,-grad@spin[axis])):
                        tr = np.einsum("ij,xji->x",tensor[a],matrix)/3
                        obs[z][i,k] += 1j*np.dot(w*val[:,i],tr)
        allowed = [-j-1.,-1.,float(j)]
        for matrix in obs:
            sub = matrix[np.ix_(indices,indices)]
            assert np.max(abs(sub-sub.conj().T))<1e-12
            assert np.max(abs(np.linalg.eigvalsh(sub)-allowed))<3e-12
    return obs


def hopping(winding,data):
    theta,w,_,_,_,_,_,_,wave = data
    root = np.exp(2j*theta[:,None]*np.array([1.,0.,-1.]))
    h = root**winding*(root-1)
    return np.einsum("x,xac,xc,xbc->ab",w/3,wave,h,wave,optimize=True)


def evaluator(winding,ratio,data):
    _,_,j,_,_,_,_,_,_ = data
    h = hopping(winding,data)
    diag = np.diag(j*(j+1)/ratio)
    H = np.block([[diag,h.conj().T],[h,diag]])
    ev,vec = np.linalg.eigh(H)
    unitary = (vec*np.exp(-1j*WIDTH*ev))@vec.conj().T
    return h,unitary


def readout(wave,data,obs):
    j = data[2]
    prob = float(np.vdot(wave,wave).real)
    populations = np.bincount(j,weights=abs(wave)**2)/prob
    correl = [float(np.vdot(wave,operator@wave).real/prob) for operator in obs]
    return {"probability_weight":prob,"B_j0_to_j4":populations[:5].tolist(),
            "B_j_above_4":float(sum(populations[5:])),
            "B_mean_j_times_j_plus_one":float(np.dot(populations,np.arange(len(populations))*
                                                        (np.arange(len(populations))+1))),
            "B_left_dot_active":correl[0],"B_left_dot_reference":correl[1]}


def simulated(cut,order):
    data = basis(cut,order)
    obs = left_correlations(data)
    j,ell = data[2],data[3]
    vac = (j==0).astype(complex)
    char1 = ((j==1)&(ell==0)).astype(complex)
    output = []
    for m in (0,1):
        h,u = evaluator(m,RATIO,data)
        weak = readout(h@vac,data,obs)
        assert np.allclose(weak["B_j0_to_j4"][:3],
                           [0.5,0.5,0.] if m==0 else [1/18,2/3,5/18],atol=2e-12)
        rows = []
        for label,psi,t_dark_over_I in (("j0",vac,0.),
                                        ("plus_i",(vac+1j*char1)/math.sqrt(2),math.pi/8),
                                        ("minus_i",(vac-1j*char1)/math.sqrt(2),math.pi/8)):
            initial = np.exp(-1j*t_dark_over_I*j*(j+1))*psi
            out = u[:,:len(j)]@initial
            assert abs(np.vdot(out,out)-1)<3e-12
            rows.append({"preparation":label,"dark_time_over_I":t_dark_over_I,
                         **readout(out[len(j):],data,obs)})
        first = u[:,:len(j)]@vac
        free = np.exp(-1j*(math.pi/8)*j*(j+1))
        twice = u@(first*np.tile(free,2))
        output.append({"winding":m,"infinitesimal":weak,"finite_pulse":rows,
                       "two_full_pulses_gap_over_I_pi_over_8":readout(twice[len(j):],data,obs)})
    return output


def compute():
    out = simulated(JMAX,112)
    minimal_order = (JMAX-1)//2+1
    # Banded Dyson expansion for projected and infinite unitary, each norm bounded.
    def tail(total_width,degree):
        x = 2*total_width
        first = x**minimal_order/math.factorial(minimal_order)*(2+2*minimal_order)**degree
        ratio = x/(minimal_order+1)*((2+2*(minimal_order+1))/(2+2*minimal_order))**degree
        return 2*first/(1-ratio)
    return {"I_gamma":RATIO,"gamma_times_pulse":WIDTH,"J_cutoff":JMAX,
            "one_pulse_dyson_state_error_bound":tail(WIDTH,0),
            "two_pulse_dyson_state_error_bound":tail(2*WIDTH,0),
            "two_pulse_dyson_j_squared_weighted_state_error_bound":tail(2*WIDTH,2),
            "winding_models":out}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,float):
        return math.isclose(a,b,abs_tol=1e-10,rel_tol=2e-9)
    return a==b


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    data = compute()
    target = HERE/"independent_results.json"
    if parser.parse_args().check:
        assert same(data,json.loads(target.read_bytes()))
    else:
        target.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("3342 full singlet rotor, finite pulse and signed angular correlations verified")
