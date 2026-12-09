"""Spectral scaling, finite-wavevector matter load, and a quantized work source."""
import json
import math
import sys
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parent
I2=np.eye(2)
X=np.array([[0,1],[1,0]],complex)
Z=np.diag([1,-1])


def hamiltonian(cfg,k):
    a,b,det,c=[cfg[j] for j in ("within_cell","across_cell","detuning","control_overlap")]
    second=c*X+math.sqrt(1-c*c)*Z
    gates=(1j*X,1j*second,X@second)
    B=np.concatenate([a*I2+b*np.exp(-1j*ki)*u for ki,u in zip(k,gates)])
    return np.block([[np.zeros((2,2)),B.conj().T],[B,det*np.eye(6)]]),B


def vertices(cfg,k,q):
    initial,B=hamiltonian(cfg,k)
    final,Bp=hamiltonian(cfg,k+q)
    D=np.diag(np.repeat(np.exp(-.5j*q),2))
    pos=np.diag(np.r_[np.ones(2),D.diagonal()])
    symmetric=(final@pos+pos@initial)/2
    endpoint=np.block([[np.zeros((2,2)),Bp.conj().T@D],[D@B,cfg["detuning"]*D]])
    return symmetric,endpoint,pos


def evaluate_port(cfg,k,q,ix,ownership):
    det=cfg["detuning"]
    energies,vecs=np.linalg.eigh(hamiltonian(cfg,k)[0])
    e,initial=energies[ix],vecs[:,ix]
    final,finals=np.linalg.eigh(hamiltonian(cfg,k+q)[0])
    dark=finals[:,np.isclose(final,det,rtol=0,atol=1e-11)]
    assert dark.shape==(8,4)
    vs,vh,pos=vertices(cfg,k,q)
    v=(1-ownership)*vs+ownership*vh
    overlap=np.linalg.norm(dark.conj().T@pos@initial)**2
    strength=np.linalg.norm(dark.conj().T@v@initial)**2
    prefactor=((1-ownership)*det+(1+ownership)*e)/2
    np.testing.assert_allclose(strength,prefactor**2*overlap,atol=1e-13)
    return {"energy":e,"coordinate_form_factor":overlap,"signed_vertex_coefficient":prefactor,
            "summed_dark_line_strength":strength}


def evolve(cfg,k,q,source,ownership,cap):
    # Invariant total crystal momentum k+q; photon absorption supplies +q to matter.
    det=cfg["detuning"]
    energies,vec=np.linalg.eigh(hamiltonian(cfg,k)[0])
    frequency=det-energies[0]
    n=cap+1
    free=np.zeros((8*n,8*n),complex)
    coupling=np.zeros_like(free)
    def cell(i):
        return slice(8*i,8*i+8)
    for i in range(n):
        ki=k+(1-i)*q
        h,_=hamiltonian(cfg,ki)
        free[cell(i),cell(i)]=h+frequency*i*np.eye(8)
        if i:
            vs,vh,_=vertices(cfg,ki,q)
            vertex=source["coupling"]*math.sqrt(i)*((1-ownership)*vs+ownership*vh)
            coupling[cell(i-1),cell(i)]=vertex
            coupling[cell(i),cell(i-1)]=vertex.conj().T
    start=np.zeros(8*n,complex)
    start[cell(1)]=vec[:,0]
    eig,transform=np.linalg.eigh(free+coupling)
    state=transform@(np.exp(-1j*source["duration"]*eig)*(transform.conj().T@start))
    probs=(np.abs(state.reshape(n,8))**2).sum(axis=1)
    photons=np.dot(np.arange(n),probs)
    ef,detector=np.linalg.eigh(hamiltonian(cfg,k+q)[0])
    dark=detector[:,np.isclose(ef,det,rtol=0,atol=1e-11)]
    pdark=np.linalg.norm(dark.conj().T@state[cell(0)])**2
    e_int=np.vdot(state,coupling@state).real
    source_change=(photons-1)*frequency
    matter_change=np.vdot(state,free@state).real-photons*frequency-energies[0]
    assert abs(e_int+source_change+matter_change)<2e-11
    strength=evaluate_port(cfg,k,q,0,ownership)["summed_dark_line_strength"]
    return {"probability_no_photon_and_dark":pdark,"first_order_probability":strength*(source["coupling"]*source["duration"])**2,
            "max_sector_population_at_end":probs[-1],"final_mean_photon_number":photons,
            "source_energy_change":source_change,"matter_energy_change":matter_change,"interaction_energy_change":e_int}


def recover(cfg,rate):
    a,b,delta,c=[cfg[j] for j in ("within_cell","across_cell","detuning","control_overlap")]
    spl=rate*math.sqrt(delta*delta+4*(3*(a*a+b*b)+2*a*b*c))
    v=rate*2*a*b/math.sqrt(delta*delta+4*(3*(a*a+b*b)+2*a*b*c))
    new_delta=rate*delta
    product=v*spl/2
    total=((spl*spl-new_delta*new_delta)/4-2*c*product)/3
    arms=sorted([(math.sqrt(total+2*product)+i*math.sqrt(total-2*product))/2 for i in (-1,1)])
    np.testing.assert_allclose(arms,rate*np.sort([a,b]),atol=1e-13)
    return {"reconstructed_unordered_arms":arms,"reconstructed_high_energy":new_delta}


def calculate(inp):
    cfg=json.loads((BASE/inp["parents"][0]).read_text(encoding="utf8"))
    k=np.array(cfg["heldout_momentum"])
    e=np.linalg.eigvalsh(hamiltonian(cfg,k)[0])[0]
    cancel=(cfg["detuning"]+e)/(cfg["detuning"]-e)
    baseline={}
    pulses={}
    for name in ["source_wavevector","second_source_wavevector"]:
        q=np.array(inp[name])
        rows={}
        for label,own in (("symmetric",0),("high_endpoint",1),("low_line_cancellation",cancel),
                          ("mixed",inp["ownership_example"])):
            rows[label]=[evaluate_port(cfg,k,q,ix,own) for ix in (0,7)]
            if name=="source_wavevector":
                drop=evolve(cfg,k,q,inp,own,inp["photon_number_cap"])
                repeat=evolve(cfg,k,q,inp,own,inp["photon_number_cap"]+2)
                assert abs(drop["probability_no_photon_and_dark"]-repeat["probability_no_photon_and_dark"])<2e-12
                pulses[label]=drop
        baseline[name]=rows
    r=baseline["source_wavevector"]["mixed"][1]
    det=cfg["detuning"]
    inferred=(2*math.sqrt(r["summed_dark_line_strength"]/r["coordinate_form_factor"])-det-r["energy"])/(r["energy"]-det)
    assert abs(inferred-inp["ownership_example"])<1e-12
    return {"uniform_check":recover(cfg,inp["static_frequency_ratio"]),"cancel_low_branch_at":cancel,
            "upper_line_ownership_inference":inferred,"finite_q":baseline,"closed_source":pulses}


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
        np.testing.assert_allclose(a,b,rtol=2e-9,atol=2e-12)


if __name__=="__main__":
    result=calculate(json.loads((BASE/"inputs.json").read_text(encoding="utf8")))
    target=BASE/"results.json"
    if "--check" in sys.argv:
        compare(result,json.loads(target.read_text(encoding="utf8")))
        print("3372 energy-scale inverse, inelastic loads and source energy balance verified")
    else:
        target.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
