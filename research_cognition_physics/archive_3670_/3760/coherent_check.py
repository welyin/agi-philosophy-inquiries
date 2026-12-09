"""Two neutral controls on parallel charge-transfer links of one finite circuit."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def calculate():
    c=read(HERE/"coherent_inputs.json")
    dev=read(HERE/c["device"])
    assert c["z"] in read(HERE/c["impedance"])["z_examples"]
    z,h,kb,f0= c["z"], dev["Planck_Js"],dev["Boltzmann_J_per_K"],dev["f0_Hz"]
    a,b,cc,d=np.array(c["positions"])
    L=dev["cells_per_axis"]
    vol=L**3
    modes, strength, cross=[],[],[]
    wavevec=[]
    lap=[]
    for m in itertools.product(range(L),repeat=3):
        if not any(m):
            continue
        k=np.array(m)*2*np.pi/L
        wavevec.append(k)
        dif=2*np.sin(k/2)
        lap.append(dif@dif)
        curl=np.cross(dif,np.eye(3)).T
        eig,pol=np.linalg.eigh(curl.T@np.diag(1+dev["lambda"]*dif*dif)@curl)
        for j in (1,2):
            freq=math.sqrt(eig[j])
            w=z*pol[c["axis"],j]**2/(2*vol*freq)
            modes.append(f0*freq);strength.append(w);cross.append(w*math.cos(k@(cc-a)))
    freq,lam,rho=np.array(modes),np.array(strength),np.array(cross)
    ks=np.stack(wavevec)
    def energy(pair):
        i,j=pair
        s=np.exp(1j*(ks@i))-np.exp(1j*(ks@j))
        return f0*z/(2*vol)*(np.sum(abs(s)**2/lap)+(j-i)@(j-i))
    work=[energy(p) for p in [(a,d),(b,cc),(a,cc),(b,d)]]
    coupling_hz=work[0]+work[1]-work[2]-work[3]
    # Real-space solve including periodic paths, independently of Fourier conductances.
    sites=np.arange(vol).reshape((L,)*3)
    mat=6*np.eye(vol)
    for axis in range(3):
        for sign in [-1,1]:
            mat[sites.ravel(),np.roll(sites,sign,axis=axis).ravel()]-=1
    charge=lambda p,q: (np.eye(vol)[sites[tuple(p)]]-np.eye(vol)[sites[tuple(q)]])
    inverse=np.linalg.inv(mat+np.ones((vol,vol))/vol)
    check=f0*z*(charge(a,b)@inverse@charge(cc,d)+(b-a)@(d-cc)/vol)
    np.testing.assert_allclose(coupling_hz,check,rtol=1e-11)
    # Disjoint impulses leave zero cross energy immediately after the two kicks.
    np.testing.assert_allclose(2*(freq@rho),-coupling_hz,rtol=1e-11)
    duration=1/(2*abs(coupling_hz))
    phase=2*np.pi*freq*duration
    radiation_phase=2*np.sum(rho*np.sin(phase))
    total_phase=np.sign(coupling_hz)*np.pi+radiation_phase
    states=list(itertools.product(range(2),repeat=2))
    target=np.array([1,1,1,-1])/2
    rows=[]
    for temp in c["temperatures_K"]:
        coth=1/np.tanh(h*freq/(2*kb*temp))
        matrix=np.zeros((4,4),dtype=complex)
        for i,(u,v) in enumerate(states):
            for j,(s,r) in enumerate(states):
                m,n=u-s,v-r
                weight=(m*m+n*n)*lam+2*m*n*rho
                dephase=np.sum(weight*(1-np.cos(phase))*coth)
                matrix[i,j]=np.exp(-dephase-1j*total_phase*(u*v-s*r))/4
        np.testing.assert_allclose(matrix,matrix.conj().T,atol=1e-14)
        assert min(np.linalg.eigvalsh(matrix))>=-1e-12
        pt=matrix.reshape(2,2,2,2).transpose(0,3,2,1).reshape(4,4)
        fidelity=float((target@matrix@target).real)
        negativity=float(-np.minimum(np.linalg.eigvalsh(pt),0).sum())
        # Uniform-in-time Gaussian bound; assign 1 MHz per static energy and 0.05 ns clock.
        # Transfer phases on the two separate controls require their own measurements.
        work_width=read(HERE/c["impedance"])["work_readout_halfwidth_Hz"]
        jitter_s=5e-11
        eps=2*np.pi*(duration*4*work_width+(abs(coupling_hz)+4*work_width)*jitter_s)
        phase_bound=eps+2*np.sum(np.abs(rho))
        conservative=0.25
        for i,(u,v) in enumerate(states):
            for s,r in states[:i]:
                di,dj=u-s,v-r
                wt=(di*di+dj*dj)*lam+2*di*dj*rho
                vmin=math.exp(-2*float(wt@coth))
                conservative+=vmin*(math.cos(phase_bound) if u*v!=s*r else 1)/8
        assert conservative<=fidelity and conservative>0.5
        rows.append({"K":temp,"graph_overlap":fidelity,"all_times_mode_bound_with_static_error":conservative,
                     "conditional_phase_uncertainty_including_radiation_rad":phase_bound,"graph_witness_margin":fidelity-0.5,
                     "negativity":negativity,"control_XZ":float(np.trace(matrix@np.kron(
                     [[0,1],[1,0]],[[1,0],[0,-1]])).real)})
    work_heat=[]
    for u,v in states:
        work_heat.append(float(np.sum(2*freq*((u+v)*lam+2*u*v*rho)*(1-np.cos(phase)))))
    return {"four_single_charge_work_over_h_MHz":[p/1e6 for p in work],
            "conditional_gap_MHz":coupling_hz/1e6,"registered_hold_ns":duration*1e9,
            "radiative_conditional_phase_rad":float(radiation_phase),
            "acute_total_conditional_phase_rad_mod_2pi":float(np.angle(np.exp(1j*total_phase))),
            "radiative_energy_left_over_h_Hz_00_01_10_11":work_heat,"readouts":rows}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for v,w in zip(a,b):compare(v,w)
    else:
        np.testing.assert_allclose(a,b,rtol=5e-10,atol=2e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    if args.check:
        compare(result,read(HERE/"coherent_results.json"))
        print("3760 four static preparations, radiative histories and control witness verified")
    else: print(json.dumps(result,indent=2,allow_nan=False))
