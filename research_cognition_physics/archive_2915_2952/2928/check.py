"""Direct finite-chain instrument and coherent energy bookkeeping."""
import argparse
import json
from math import ceil, log, pi, sqrt
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def close_tree(new,old):
    if isinstance(new,dict):
        return new.keys()==old.keys() and all(close_tree(new[k],old[k]) for k in new)
    if isinstance(new,list):
        return len(new)==len(old) and all(close_tree(a,b) for a,b in zip(new,old))
    return bool(np.isclose(new,old,rtol=2e-11,atol=4e-13))


def complex_pair(z):
    return [float(z.real),float(z.imag)]


def pulse_from_source(counts,gain):
    # Both directions of each source unit are addressed coherently. Boundary proposals fail.
    probabilities=np.array(counts)/sum(counts)
    w=np.zeros((5,5),dtype=complex)
    for site,p in enumerate(probabilities):
        for side in (-1,1):
            neighbor=site+side
            if 0<=neighbor<5:
                left=min(site,neighbor)
                w[left+1,left]+=1j*p*gain/2
                w[left,left+1]-=1j*p*gain/2
    return w


def energy_block(operator,energies,capacity):
    # Compression of a full work-conserving gate to the instrument's success port.
    nlevels=capacity+1
    out=np.zeros((5*nlevels,5*nlevels),dtype=complex)
    for i,ei in enumerate(energies):
        for n in range(nlevels):
            E=n+ei
            # Only whole total-energy sectors are used. Incomplete sectors always fail.
            if E-max(energies)<0 or E-min(energies)>capacity:
                continue
            for j,ej in enumerate(energies):
                out[j*nlevels+E-ej,i*nlevels+n]=operator[j,i]
    return out


def run(inp):
    sites=np.array(inp["site_coordinates"])
    bonds=np.sqrt((2-sites[:-1])*(3+sites[:-1]))/2
    H=np.diag(bonds,1)+np.diag(bonds,-1)
    D=np.diag(sites/inp["dipole_divisor"])
    eig,U=np.linalg.eigh(H)
    energies=eig.round().astype(int)
    assert np.allclose(eig,range(-2,3))
    U*=np.sign(U[0,:])
    g=U[:,0]
    f=U[:,2]
    parity=np.eye(5)[::-1]
    assert np.allclose(parity@H@parity,H) and np.allclose(parity@D@parity,-D)
    candidate=inp["candidate_source_counts"]
    alternate=inp["competitor_source_counts"]
    assert np.array_equal(2*np.convolve([1,2,1],[1,2,1]),candidate)
    assert sum(candidate)==sum(alternate)==inp["source_units"]

    def amplitudes(t,W):
        prop=(U*np.exp(-1j*t*eig))@U.T
        return f@D@prop@D@g, f@D@prop@W@g

    def diff(t,phi,W):
        ref,signal=amplitudes(t,W)
        return (ref.conjugate()*np.exp(1j*phi)*signal).real

    tm=inp["training_time_over_pi"]*pi
    phi_ref=inp["training_readout_phase_over_pi"]*pi
    observed=inp["synthetic_training_raw_plus_minus_probability"]
    unit_gain=diff(tm,phi_ref,pulse_from_source(candidate,1))
    gain=observed/unit_gain
    assert 0<gain<1
    cap=inp["battery_levels"][1]
    n0=inp["initial_battery_energy"]
    total=n0+inp["initial_energy"]
    nfinal=total-inp["final_energy"]
    levels=cap+1
    K_D=energy_block(U.T@D@U,energies,cap)
    energy_labels=(energies[:,None]+np.arange(levels)).ravel()
    assert np.allclose(K_D*(energy_labels[:,None]-energy_labels[None,:]),0)
    output={}
    for name,counts in [("split_source",candidate),("redistributed_source",alternate)]:
        W=pulse_from_source(counts,gain)
        assert np.allclose(parity@W@parity,-W) and np.allclose(W,W.T.conj())
        assert np.linalg.norm(W,ord=2)<=1
        assert np.isclose(diff(tm,phi_ref,W),observed)
        K_W=energy_block(U.T@W@U,energies,cap)
        assert np.allclose(K_W*(energy_labels[:,None]-energy_labels[None,:]),0)
        u=W[2,1].imag
        o=W[1,0].imag
        rows=[]
        for value in [inp["training_time_over_pi"]]+inp["test_times_over_pi"]:
            theta=value*pi
            ref,signal=amplitudes(theta,W)
            direct=-1j*sqrt(6)/16*((o+sqrt(6)*u)*np.exp(1j*theta)+(3*o-sqrt(6)*u)*np.exp(-1j*theta))
            assert np.allclose(signal,direct) and np.allclose(ref,sqrt(6)*np.exp(1j*theta)/8)
            # In the common time convention the PROP acts only on material (compensated waiting).
            prop=np.repeat(np.exp(-1j*energies*theta),levels)
            lifted=(K_D@(prop*K_W[:,n0])).reshape(5,levels)
            assert np.allclose(lifted[2,nfinal],signal)
            assert np.count_nonzero(abs(lifted[2])>1e-13)<=1
            # If the free battery phases also accrue with the material, total H is constant.
            passive=np.exp(-1j*energy_labels*theta)
            passive_amp=(K_D@(passive*K_W[:,n0])).reshape(5,levels)[2,nfinal]
            assert np.allclose(passive_amp,np.exp(-1j*total*theta)*amplitudes(0,W)[1])
            kround=int(round(4*value))
            assert np.isclose(kround*pi/4,theta)
            fiducial=np.exp(-2j*pi*np.arange(8)/8)/sqrt(8)
            returned=np.array([np.roll(fiducial,kround*n) for n in range(levels)])
            phases=returned@fiducial.conj()
            assert np.allclose(returned,phases[:,None]*fiducial)
            compensated=passive*np.tile(phases,len(energies))
            paid_amp=(K_D@(compensated*K_W[:,n0])).reshape(5,levels)[2,nfinal]
            assert np.allclose(paid_amp,signal)
            ports=[]
            for phase in inp["test_phases_over_pi"]:
                a=np.exp(1j*phase*pi)*signal
                plus=float(abs(ref+a)**2/4)
                minus=float(abs(ref-a)**2/4)
                assert np.isclose(plus-minus,diff(theta,phase*pi,W))
                ports.append({"phase_over_pi":phase,"plus":plus,"minus":minus,
                              "other":1-plus-minus,"difference":plus-minus})
            rows.append({"time_over_pi":value,"reference_amplitude":complex_pair(ref),
                "weak_amplitude":complex_pair(signal),"ports":ports})
        output[name]={"inner":u,"outer":o,"windows":rows}
    cand=output["split_source"]["windows"][1]["ports"][1]["difference"]
    rival=output["redistributed_source"]["windows"][1]["ports"][1]["difference"]
    gap=abs(cand-rival)
    obs_error=inp["training_extra_absolute_error_assumed"]
    bias=inp["test_extra_absolute_error_assumed"]
    fit_width=max(abs(cand),abs(rival))*obs_error/abs(observed)
    remaining=gap/2-fit_width-bias
    assert remaining>0
    shots=ceil(2*log(2/inp["two_sided_sampling_failure_probability"])/remaining**2)
    return {"gain_from_training":gain,"models":output,"test_pi_over_2_raw_separation":gap,
      "max_accepted_training_propagation_to_test":fit_width,"half_separation_after_bias_budget":remaining,
      "Hoeffding_trials_for_test_one_quadrature_conditional_on_training":shots,
      "intermediate_odd_battery_energies":[total+1,total-1],"final_battery_energy":nfinal}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    opt=parser.add_mutually_exclusive_group()
    opt.add_argument("--check",action="store_true")
    opt.add_argument("--write",action="store_true")
    args=parser.parse_args()
    result=run(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    if args.check:
        assert close_tree(result,json.loads((HERE/"results.json").read_text(encoding="utf-8")))
        print("2928 finite material and saved ports agree")
    elif args.write:
        (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    else:
        print(json.dumps(result,indent=2,allow_nan=False))
