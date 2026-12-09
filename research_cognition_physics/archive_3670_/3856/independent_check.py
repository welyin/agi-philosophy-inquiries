"""Same-spectrum opposite staggered bias on two original dimer paths."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
p=json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8"))


def evolve(H,t):
    e,v=np.linalg.eigh(H)
    return (v*np.exp(-2j*math.pi*e*t))@v.conj().T


def physical(site_hz):
    config=np.array([list(map(int,x)) for x in p["ordered_states"]])
    energies=config@site_hz
    return energies-energies[0]


def check_charge_inversion():
    # Matter occupations and fixed outer link uniquely specify every interior link.
    counts={}
    for n in (3,8,12):
        seen=set()
        for interior in itertools.product((0,1),repeat=n-1):
            if any(l*r for l,r in zip(interior,interior[1:])):
                continue
            padded=(0,*interior,0)
            matter=tuple(1-l-r for l,r in zip(padded,padded[1:]))
            recon=[0]
            for m in matter:
                recon.append(1-m-recon[-1])
            assert tuple(recon)==padded and matter not in seen
            seen.add(matter)
        counts[str(n)]=len(seen)
    return counts


def run():
    k=p["kappa_per_edge_Hz"]
    j=k/math.sqrt(2)
    T=1/(2*k)
    tau=1/(8*j)
    m,l,r=np.eye(3)
    B=(l+r)/math.sqrt(2)
    D=(l-r)/math.sqrt(2)
    zero,one=np.eye(2)
    X=np.array([[0,1],[1,0]])
    H0=(np.outer(m,B)+np.outer(B,m))*j
    analysis=evolve(H0,tau)
    init=(np.kron(B,zero)-1j*np.kron(D,one))/math.sqrt(2)
    central_signed=2*np.outer(m,m)-np.eye(3)
    read=np.kron(analysis.conj().T@central_signed@analysis,X)
    rows={}
    final=[]
    for sign in (-1,1):
        site=np.array([0,sign*j/2,0,-sign*j/2,0])
        detuning=physical(site)
        H=H0+np.diag(detuning)
        U=evolve(H,T)
        out=np.kron(U,np.eye(2))@init
        final.append(out)
        target=(-np.kron(B,zero)+1j*sign*np.kron(m,one))/math.sqrt(2)
        assert np.max(abs(out-target))<2e-14
        probs=abs(out.reshape(3,2))**2
        # Gate emitter or absorber only when central matter site is empty.
        n=p["energy_bank_initial_number"]
        pulse=math.pi/(math.sqrt(n)+math.sqrt(n+1))
        absorption=math.sin(pulse*math.sqrt(n))**2
        emission=math.sin(pulse*math.sqrt(n+1))**2
        gain=emission*probs[1:,1].sum()-absorption*probs[1:,0].sum()
        rows[str(sign)]={"site_biases_Hz":site.tolist(),"dimer_detunings_Hz":detuning[1:].tolist(),
                         "full_spectrum_Hz":np.linalg.eigvalsh(H).tolist(),
                         "M_probability":float(probs[0].sum()),
                         "original_balanced_bank_photon_gain":float(gain),
                         "central_after_analyzer_times_original_partner_X":float(np.vdot(out,read@out).real)}
    assert abs(np.vdot(*final))<2e-14
    assert abs(rows["1"]["central_after_analyzer_times_original_partner_X"]-1)<1e-13
    assert abs(rows["-1"]["central_after_analyzer_times_original_partner_X"]+1)<1e-13
    for fname in ("full_spectrum_Hz","original_balanced_bank_photon_gain","M_probability"):
        assert np.allclose(rows["1"][fname],rows["-1"][fname],atol=1e-13)
    # Arbitrarily strong uniform linear slope is only a constant inside this three-state sector.
    assert np.allclose(physical(np.arange(5)*57),0)
    delta=j*p["assumed_relative_each_edge_amplitude_error"]+p["assumed_each_detuning_error_Hz"]
    dt=p["assumed_pulse_time_error_s"]
    err_main=2*math.pi*(T*delta+dt*(k+delta))
    err_analyzer=2*math.pi*(tau*delta+dt*(j+delta))
    corr_err=(2*(err_main+err_analyzer+p["assumed_preparation_trace_distance"])
              +2*math.sin(p["assumed_partner_X_axis_error_rad"]/2)
              +p["assumed_bound_on_absolute_mean_readout_error"])
    return {"analytic_interest":"staggered background orientation is not identified by amount or sign of bank work",
            "density_fixed_open_charge_inversion_counts":check_charge_inversion(),
            "main_duration_ms":1000*T,"new_analyzer_duration_ms":1000*tau,
            "linear_slope_57_Hz_per_well_projected_Hz":physical(np.arange(5)*57).tolist(),
            "sublattice_offset_all_odd_1Hz_projected_Hz":physical(np.array([0,1,0,1,0])).tolist(),
            "opposite_orientations":rows,"joint_state_overlap_abs":abs(np.vdot(*final)),
            "opposite_orientation_heldout_correlation_min_abs_at_design_tolerances":1-corr_err,
            "separate_main_unitary_error_bound":err_main,"separate_analyzer_unitary_error_bound":err_analyzer}


def clean(value):
    if isinstance(value,dict):
        return {k:clean(v) for k,v in value.items()}
    if isinstance(value,list):
        return [clean(v) for v in value]
    if isinstance(value,str) or isinstance(value,int):
        return value
    return 0. if abs(value)<1e-13 else float(format(value,".10g"))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    output=json.dumps(clean(run()),indent=2,ensure_ascii=False)+"\n"
    target=HERE/"independent_results.json"
    if args.check:
        if target.read_text(encoding="utf-8")!=output:
            raise SystemExit("3856 independent output differs")
        print("3856 independent results match")
    else:
        target.write_text(output,encoding="utf-8")
