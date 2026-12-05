"""Explicit two-quantum source and energy-conserving local comparator."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def sine_reference(N):
    coeff=np.zeros(N+2)
    coeff[1:N+1]=np.sqrt(2/(N+1))*np.sin(np.pi*np.arange(1,N+1)/(N+1))
    return coeff


def apparatus(N,p,phase,analyzer=False):
    J=N+2
    U=np.eye(2*J,dtype=complex)
    for j in range(1,J):
        indexes=[j,J+j-1]
        c=np.sqrt(1-p)
        s=np.sqrt(p)*np.exp(1j*phase)
        block=np.array([[c,s.conjugate()],[s,-c]]) if analyzer else np.array([[c,-s.conjugate()],[s,c]])
        U[np.ix_(indexes,indexes)]=block
    H=np.r_[2*np.arange(J),2*np.arange(J)+2]
    assert np.allclose(U.conj().T @ U,np.eye(2*J))
    assert np.allclose((H[:,None]-H[None,:])*U,0)
    return U


def make(N,p,phase):
    r=sine_reference(N)
    initial=np.kron([1,0],r)
    final=apparatus(N,p,phase) @ initial
    amps=final.reshape(2,-1)
    return amps @ amps.conj().T


def comparison(state,N,phase):
    r=sine_reference(N)
    U=apparatus(N,.5,phase,analyzer=True)
    after=U @ np.kron(state,np.outer(r,r)) @ U.conj().T
    return float(2*np.trace(after[:len(r),:len(r)]).real-1)


def run():
    data=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    N=data["pump_levels"]
    M=data["comparison_levels"]
    p=data["excitation_probability"]
    eta=np.cos(np.pi/(N+1))
    eta_read=np.cos(np.pi/(M+1))
    W=np.sinc(data["gate_duration_over_pi"])
    F=np.array([[0,np.sqrt(2)*W],[np.sqrt(2)*W,4]])
    fluxes=[]
    number_records=[]
    for phase in (0,np.pi, np.pi/2):
        rho=make(N,p,phase)
        assert np.isclose(rho[1,1],p)
        contrast=comparison(rho,M,0)
        shifted=comparison(rho,M,np.pi/2)
        assert np.isclose(contrast,2*eta_read*rho[1,0].real)
        assert np.isclose(abs(shifted),2*eta_read*abs(rho[1,0].imag))
        observed=4*p+np.sqrt(2)*W*contrast/eta_read
        direct=float(np.trace(F@rho).real)
        assert abs(observed-direct)<1e-12
        fluxes.append(round(direct,10))
        number_records.append(round(float(2*rho[1,1].real),9))
    lower=2-np.sqrt(4+2*(W*eta)**2)
    pop=(1-2/np.sqrt(4+2*(W*eta)**2))/2
    assert abs(np.trace(F@make(N,pop,np.pi)).real-lower)<1e-12
    assert fluxes[0]>0>fluxes[1]
    assert np.isclose(np.sinc(1.),0)
    return {"round":2754,"source_adjacent_overlap":round(float(eta),10),
            "comparator_contrast":round(float(eta_read),10),"averaged_gate_second_harmonic":round(float(W),10),
            "phase_zero_pi_halfpi_flux_over_Gamma":fluxes,"number_means":number_records,
            "optimal_excitation":round(float(pop),10),"least_mean_for_this_source_class":round(float(lower),10),
            "whole_half_period_normalized_flux_for_all_phases":round(4*p,10)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    payload=(json.dumps(run(),indent=2,ensure_ascii=False)+"\n").encode()
    path=HERE/"results.json"
    if args.check:
        assert path.read_bytes()==payload
    else:
        path.write_bytes(payload)
    print("2754 main",hashlib.sha256(payload).hexdigest()[:12])
