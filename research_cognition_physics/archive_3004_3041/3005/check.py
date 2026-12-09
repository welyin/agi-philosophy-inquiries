"""Interfering clock-conversion paths with a finite autonomous relay and a counted energy reservoir."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def propagator(h,time):
    en,v=np.linalg.eigh(h)
    return (v*np.exp(-1j*en*time)) @ v.conj().T


def old_matter_matrix_elements():
    def swap(i,j):
        bit=np.arange(8)
        mask=((bit>>i)^(bit>>j))&1
        return np.eye(8)[bit^(mask<<i)^(mask<<j)]
    aw=swap(0,1)/2-np.eye(8)/4
    ab=swap(0,2)/2-np.eye(8)/4
    ix=np.ix_([1,2,4],[1,2,4])
    en,v=np.linalg.eigh((aw+ab)[ix])
    dx=v.T@(aw-ab)[ix]@v
    np.testing.assert_allclose(en,[-1,0,.5],atol=5e-15)
    assert abs(abs(dx[1,0])-np.sqrt(3)/2)<1e-14 and np.linalg.norm(dx[-1])<1e-14
    # Second physical clock is a distinct s/t0 dimer; the two m=0 basis vectors
    # are |01>, |10>, and the actual difference of site polarizations is diagonal.
    u=np.array([[1,1],[-1,1]],float)/np.sqrt(2)
    np.testing.assert_allclose(u.T@np.diag([1,-1])@u,[[0,1],[1,0]],atol=3e-15)
    return {"triplet_clock_gap_source":float(en[1]-en[0]),"three_spin_D_transition":float(abs(dx[1,0])),
            "dimer_polarization_transition":1.}


def direct(cfg,eps,start,dark,time_half,time_full):
    a,b=cfg["g_A"],cfg["g_B"]
    h=np.diag(eps)+np.array([[0,a,0],[a,0,b],[0,b,0]])
    en=np.linalg.eigvalsh(h)
    span=float(np.ptp(en))
    T=cfg["dark_test_time"]
    assert span<=cfg["independent_full_bandwidth_bound_direct"] and T*span<np.pi
    surv=abs(np.vdot(dark,propagator(h,T)@dark))**2
    center=float(np.vdot(dark,h@dark).real)
    var=float(np.linalg.norm(h@dark-center*dark)**2)
    target=(a*b/(a*a+b*b))**2*(eps[0]-eps[2])**2
    assert abs(var-target)<1e-14
    assert 4*T*T*var/np.pi**2 <= 1-surv+1e-13 and 1-surv<=T*T*var+1e-13
    return {"bandwidth":span,"dark_energy_variance":var,"dark_survival":float(surv),
            "relay_probability_at_half_from_A":float(abs((propagator(h,time_half)@start)[1])**2),
            "B_probability_at_full_from_A":float(abs((propagator(h,time_full)@start)[2])**2)}


def battery(cfg,psi_b,half,full):
    n=cfg["reservoir_maximum_number"]+1
    w=cfg["reservoir_step"]
    ga,gb=cfg["g_A"],cfg["g_B"]
    gaps=cfg["assisted_gaps_A_M_B"]
    # Physical orbitals A,M,B and the bypass C. All share the same m=0,...,K reservoir.
    hbare=np.diag(np.repeat([*gaps,cfg["reference_energy"]],n)+np.tile(w*np.arange(n),4))
    v=np.zeros_like(hbare)
    for m in range(n):
        v[m,n+m]=v[n+m,m]=ga
        if m+1<n:
            v[n+m,2*n+m+1]=v[2*n+m+1,n+m]=gb
    assert np.linalg.norm(hbare@v-v@hbare)<1e-13
    h=hbare+v
    assert np.linalg.norm(h,2)<cfg["registered_probability_budget"]["spectrum_norm_upper_including_reference_and_reservoir"]
    gauss=np.eye(4)
    A,_,B,C=[np.kron(row,psi_b) for row in gauss]
    relay_rows=slice(n,2*n)
    mid=propagator(h,half)@((A-B)/np.sqrt(2))
    p_m=float(np.linalg.norm(mid[relay_rows])**2)
    u=propagator(h,full)
    to=(u@A).reshape(4,n)
    bypass=(u@C).reshape(4,n)
    prob_b=float(np.linalg.norm(to[2])**2)
    mean_drift=float(np.dot(np.arange(n),np.sum(abs(to)**2,axis=0)-abs(psi_b)**2))
    # In independent trials, initialize one excitation entangled between A|1_J>
    # and C|0_J>. The successful Bell projection retains its whole reservoir vector.
    phi_adjust=-np.exp(-1j*w*full)
    bell_out=(phi_adjust*to[2]+bypass[3])/2
    f=float(np.linalg.norm(bell_out)**2)
    shift=np.diag(np.ones(n-1),k=-1)
    nu=np.vdot(psi_b,shift@psi_b)
    # Both ends of the bare dark preparation have complete resonant triple paths.
    assert abs(psi_b[0])+abs(psi_b[-1])<1e-13
    assert abs(p_m-(1-nu.real)/2)<1e-12 and abs(f-(1+nu.real)/2)<1e-12
    assert abs(prob_b-1)<1e-12 and abs(mean_drift-1)<1e-12
    dressed=(A-np.kron(gauss[2],shift@psi_b))/np.sqrt(2)
    assert np.linalg.norm((propagator(h,half)@dressed)[relay_rows])<1e-12
    return {"actual_reservoir_shift_overlap":[float(nu.real),float(nu.imag)],
            "relay_from_same_battery_dark_at_half":p_m,"receiver_population_at_full":prob_b,
            "partner_Bell_fidelity_at_full":f,"mean_reservoir_energy_increase":w*mean_drift,
            "relay_from_branch_shifted_dark_at_half":0.0}


def evaluate(cfg):
    g=np.hypot(cfg["g_A"],cfg["g_B"])
    dark=np.array([cfg["g_B"],0,-cfg["g_A"]])/g
    full=np.pi/g
    half=full/2
    rows={key:direct(cfg,eps,np.eye(3)[0],dark,half,full)
          for key,eps in cfg["direct_station_gaps_in_order_A_M_B"].items()}
    unit=np.eye(cfg["reservoir_maximum_number"]+1)
    initial={"number_2":unit[2],"equal_2_3":(unit[2]+unit[3])/np.sqrt(2),
             "opposite_2_3":(unit[2]-unit[3])/np.sqrt(2)}
    check=cfg["registered_probability_budget"]
    bound=lambda t:(check["prepared_and_measured_trace_distance"]+t*check["loaded_hamiltonian_norm_error"]
                     +check["spectrum_norm_upper_including_reference_and_reservoir"]*check["clock_error"]
                     +check["analyzer_phase_error"]+check["statistics_per_probability"])
    ratio=cfg["g_A"]*cfg["g_B"]/g**2
    return {"old_material":old_matter_matrix_elements(),"direct":rows,
            "half_and_full_times":[half,full],"assisted":{k:battery(cfg,x,half,full) for k,x in initial.items()},
            "dark_test_total_probability_error":bound(cfg["dark_test_time"]),
            "largest_total_probability_error":bound(full),"loss_bound_if_measured_loss_at_most_0.001":
            np.pi*np.sqrt(.001+bound(cfg["dark_test_time"]))/(2*cfg["dark_test_time"]*ratio),
            "independent_shots_per_setting":math.ceil(math.log(2*check["max_settings"]/check["family_failure"])
                                                       /(2*check["statistics_per_probability"]**2))}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,atol=1e-11,rtol=1e-10)


if __name__=="__main__":
    parse=argparse.ArgumentParser()
    cli=parse.add_mutually_exclusive_group(required=True)
    cli.add_argument("--write",action="store_true")
    cli.add_argument("--check",action="store_true")
    args=parse.parse_args()
    rows=evaluate(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    path=HERE/"results.json"
    if args.write:
        with path.open("x",encoding="utf-8") as handle:
            json.dump(rows,handle,allow_nan=False,indent=2)
            handle.write("\n")
    else:
        compare(rows,json.loads(path.read_text(encoding="utf-8")))
        print("3005: two material clocks, genuine relay, common-battery dark port and partner delivery passed")
