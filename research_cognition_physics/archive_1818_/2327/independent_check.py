"""Orbital stress from an equal-energy material interface and two circular reservoirs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def verify(x, y):
    np.testing.assert_allclose(x,y,atol=2e-12,rtol=0)


def rounded(x):
    y=round(float(np.real(x)),9)
    return y if y else 0.


def mechanical_operators():
    # mu=omega=hbar=1. Columns at occupations <=2 have no cutoff error.
    dim=6
    a=np.diag(np.sqrt(np.arange(1,dim)),1)
    identity=np.eye(dim)
    ax,ay=np.kron(a,identity),np.kron(identity,a)
    h=ax.T@ax+ay.T@ay
    x,y=[(v+v.T)/np.sqrt(2) for v in (ax,ay)]
    px,py=[(v-v.T)/(1j*np.sqrt(2)) for v in (ax,ay)]
    plus=(px@px-py@py-x@x+y@y)/2
    cross=px@py-x@y
    angular=x@py-y@px
    ground=np.eye(dim*dim)[:,0]
    cart_plus=(np.eye(dim*dim)[:,2*dim]-np.eye(dim*dim)[:,2])/np.sqrt(2)
    cart_cross=np.eye(dim*dim)[:,dim+1]
    circ=[(cart_plus+1j*s*cart_cross)/np.sqrt(2) for s in (1,-1)]
    modes=np.column_stack([ground,*circ])
    verify(modes.conj().T@angular@modes,np.diag([0,2,-2]))
    verify(modes.conj().T@h@modes,np.diag([0,2,2]))
    low=np.diag(h)<=2
    def double_derivative(q):
        return -(h@(h@q-q@h)-(h@q-q@h)@h)
    for stress,quad in [(plus,(x@x-y@y)/4),(cross,x@y/2)]:
        verify((stress-double_derivative(quad))[np.ix_(low,low)],0.)
        for n in (0,1,2):
            keep=np.diag(h)==n
            verify(stress[np.ix_(keep,keep)],0.)
    return [modes.conj().T@s@modes for s in (plus,cross)]


def write_columns(reservoir):
    # Source I and S are degenerate. Both physical angular transfers are funded locally.
    n=reservoir.shape[0]-1
    ground=np.zeros((3,n+1,n+1),complex)
    excited=np.zeros_like(ground)
    ground[0]=reservoir
    excited[1,:-1,1:]=reservoir[1:,1:]/np.sqrt(2)
    excited[2,1:,:-1]=reservoir[1:,1:]/np.sqrt(2)
    verify(np.vdot(ground,ground),1.)
    verify(np.vdot(excited,excited),1.)
    verify(np.vdot(ground,excited),0.)
    return ground,excited


def reverse_physical_swap(ground,excited):
    # Inverse of the same local unitary: swap each original input with its normalized
    # circular pair, leaving the orthogonal superposition and the vacuum untouched.
    restored=[]
    for vector in (ground,excited):
        restored_i=np.zeros_like(vector[0])
        restored_i[1:,1:]=(vector[1,:-1,1:]+vector[2,1:,:-1])/np.sqrt(2)
        leftover=(vector[1,:-1,1:]-vector[2,1:,:-1])/np.sqrt(2)
        verify(leftover,0.)
        restored.append(np.stack([vector[0],restored_i]))
    verify(restored[0][0],ground[0])
    verify(restored[1][1],ground[0])
    # Project both original material/partner Bell and original circular reservoirs.
    values=[]
    for flags in (np.array([[1,0],[1,0]]),np.eye(2)):
        amplitude=sum(np.vdot(ground[0],item[i])*flags[i] for i,item in enumerate(restored))/2
        values.append(rounded(np.vdot(amplitude,amplitude)))
    return values


def evaluate(stresses,n,axis_angle,hold,number_only=False):
    levels=np.arange(n+1)
    coeff=np.sqrt(2/(n+1))*np.sin(np.pi*levels/(n+1))
    if number_only:
        coeff[:]=0.
        coeff[max(1,n//2)]=1.
    pos=coeff*np.exp(-2j*axis_angle*levels)
    reservoir=np.outer(pos,pos.conj())
    ground,excited=write_columns(reservoir)
    state=(ground+excited)/np.sqrt(2)
    i,j=np.meshgrid(levels,levels,indexing="ij")
    e=2*(i+j)[None,:,:]+np.array([0,2,2])[:,None,None]
    lz=2*(i-j)[None,:,:]+np.array([0,2,-2])[:,None,None]
    # Sector-resolved conservation, not just equal expectation values.
    def histogram(x,weights):
        labels=np.arange(-4*n,4*n+3)
        return np.array([weights[x==v].sum() for v in labels])
    for observable in (e,lz):
        verify(histogram(observable,abs(ground)**2),histogram(observable,abs(excited)**2))
    state=state*np.exp(-1j*hold*e)
    data=state.reshape(3,-1)
    rho=data@data.conj().T
    values=np.array([np.trace(rho@s).real for s in stresses])
    opposite=((ground-excited)*np.exp(-1j*hold*e)/np.sqrt(2)).reshape(3,-1)
    # The two signed preparations can have a large same-frequency donor stress:
    # its entire density matrix is the same, so it cancels in the signed comparison.
    verify(data.T@data.conj(),opposite.T@opposite.conj())
    verify([np.trace((opposite@opposite.conj().T)@s).real for s in stresses],-values)
    eta=0. if number_only else np.cos(np.pi/(n+1))
    verify(values,-eta*np.cos(2*hold)*np.array([np.cos(2*axis_angle),np.sin(2*axis_angle)]))
    verify(np.trace(rho@np.diag([0,2,2])),1.)
    bell,record=reverse_physical_swap(ground,excited)
    return {"axis_radians":rounded(axis_angle),"dwell_in_omega_units":rounded(hold),
            "integrated_plus_cross_stress_over_hbar_omega":list(map(rounded,values)),
            "mean_material_excitation_in_hbar_omega":1.,
            "bell_return_without_retained_record":bell,"bell_return_with_orthogonal_record":record}


def calculate():
    stresses=mechanical_operators()
    n=8
    old=json.loads((HERE/"../2322/results.json").read_bytes())
    splitting=old["resonant_contact"]["resonant_storage_gap"]
    return {"round":2327,"proposal":"finite circular pair reservoirs in the same moving material",
            "illustrative_two_quantum_gap_in_old_units":splitting,
            "hbar_omega_in_old_units":rounded(splitting/2),"occupied_pair_levels_per_circular_mode":n,
            "coherent_force_scale":rounded(np.cos(np.pi/(n+1))),
            "settings":[evaluate(stresses,n,theta,t) for theta,t in
                        ((0.,0.),(np.pi/4,0.),(np.pi/8,np.pi/6),(np.pi/4,np.pi/2))],
            "sharp_energy_and_angular_inventory":evaluate(stresses,n,np.pi/4,0.,True),
            "observed_gravitation":False}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    data=(json.dumps(calculate(),indent=2,allow_nan=False)+"\n").encode("utf-8")
    path=HERE/"independent_results.json"
    if p.parse_args().check:
        if data!=path.read_bytes():
            raise SystemExit("2327 independent replay mismatch")
    else:
        with path.open("xb") as out:
            out.write(data)
    print("2327 independent",hashlib.sha256(data).hexdigest()[:12])
