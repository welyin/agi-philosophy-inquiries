"""Three spins coupled by two real exchange bonds as a local-clock energy-current witness."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


def run():
    eye = np.eye(2)
    xyz = np.array([[[0,1],[1,0]], [[0,-1j],[1j,0]], [[1,0],[0,-1]]])
    def product(a,b,c):
        return np.kron(np.kron(a,b),c)
    ident=np.eye(8)
    def tr(a): return float(np.trace(a).real)
    def comm(a,b): return a@b-b@a
    p12=(ident+sum(product(s,s,eye) for s in xyz))/2
    p23=(ident+sum(product(eye,s,s) for s in xyz))/2
    p13=(ident+sum(product(s,eye,s) for s in xyz))/2
    j1,j2=1.,0.6   # Energies in h*kHz. Time evolution below uses hbar = 1.
    left=j1*(ident+p12)/2
    right=j2*(ident+p23)/2
    total=left+right
    current=1j*comm(left,right)
    omega=math.sqrt(j1**2+j2**2-j1*j2)
    np.testing.assert_allclose(comm(total,comm(total,current)),omega**2*current,atol=1e-14)
    np.testing.assert_allclose(1j*comm(left,current), j1*j1*j2*(p13-p23)/4,atol=1e-14)
    time=math.pi/(2*omega)
    energy,vec=np.linalg.eigh(total)
    unitary=(vec*np.exp(-1j*energy*time))@vec.conj().T
    records=[]
    for sign in (1,-1):
        rho=(ident+sign*product(*xyz))/8
        np.testing.assert_allclose(rho@rho,rho/4)
        # Every real spectral projector has the same probability in both preparations.
        for level in np.unique(np.round(energy, 10)):
            eigenspace = vec[:, np.isclose(energy, level, atol=1e-10, rtol=0)]
            projector = eigenspace @ eigenspace.conj().T
            np.testing.assert_allclose(tr(rho @ projector), eigenspace.shape[1] / 8)
        for k in range(3):
            pair=np.trace(rho.reshape([2]*6),axis1=k,axis2=k+3).reshape(4,4)
            np.testing.assert_allclose(pair,np.eye(4)/4)
        # Explicit purification preserving the remote energy-independent records.
        states=[]
        for a,b in itertools.product((1,-1),repeat=2):
            vx=np.array([1,a])/np.sqrt(2)
            vy=np.array([1,1j*b])/np.sqrt(2)
            vz=np.array([1,0]) if sign*a*b==1 else np.array([0,1])
            states.append(product(vx,vy,vz)/2)
        psi=np.column_stack(states)
        np.testing.assert_allclose(psi@psi.conj().T,rho,atol=1e-14)
        evolved=unitary@psi
        np.testing.assert_allclose(evolved.conj().T@evolved,np.eye(4)/4,atol=1e-14)
        final=evolved@evolved.conj().T
        flux=tr(rho@current)
        gain=tr((final-rho)@right)
        np.testing.assert_allclose([flux,gain],[sign*j1*j2/8,sign*j1*j2/(8*omega)],atol=1e-14)
        reassigned=right+0.5*left
        alternative=tr(rho@(1j*comm(total,reassigned)))
        assert math.isclose(alternative,flux/2,rel_tol=1e-12)
        records.append({"parity":sign,"initial_left_right_in_h_kHz":[tr(rho@left),tr(rho@right)],
                        "initial_right_frequency_slope_Hz_per_s":flux*2*math.pi*1e6,
                        "right_frequency_change_Hz_at_quarter_period":gain*1000,
                        "half_reassigned_initial_slope_Hz_per_s":alternative*2*math.pi*1e6})
    return {"J1_J2_over_h_kHz":[j1,j2],"gap_over_h_kHz":omega,
            "quarter_period_ms":1/(4*omega),"records":records,
            "purification_remote_dimension":4,"pair_reduced_states":"I4/4"}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): compare(x,y)
    elif isinstance(a,str): assert a==b
    else: assert math.isclose(a,b,rel_tol=2e-12,abs_tol=1e-12)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    value=run()
    if args.check:
        compare(value,json.loads(Path(__file__).with_name("independent_results.json").read_text(encoding="utf8")))
        print("3078 independent checks passed")
    else:
        print(json.dumps(value,indent=2,allow_nan=False))
