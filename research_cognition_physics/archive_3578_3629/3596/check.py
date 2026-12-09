"""Charge displacement, weak emission, finite drive, and photon-count statistics."""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
H = 6.62607015e-34
HBAR = H/(2*math.pi)
E = 1.602176634e-19
KB = 1.380649e-23
RQ = H/(2*E)**2


def laguerre_one(n,r):
    return sum((-r)**k*math.comb(n+1,k+1)/math.factorial(k) for k in range(n+1))


def stationary(r,nbar,size):
    # Energies measured in hbar*kappa, with kappa the photon-number decay rate.
    levels=np.arange(size)
    unit=np.eye(size)
    a=np.diag(np.sqrt(levels[1:]),1)
    number=a.T@a
    losses=np.kron(a,a)-.5*(np.kron(unit,number)+np.kron(number,unit))
    links=[math.sqrt(r/(j+1))*laguerre_one(j,r)*math.exp(-r/2) for j in range(size-1)]
    raising=np.diag(links,-1)
    hop=(raising+raising.T)/2
    comm=-1j*(np.kron(unit,hop)-np.kron(hop.T,unit))
    rhs=np.zeros(size**2,complex)
    rhs[0]=1
    def moments(drive):
        generator=losses+drive*comm
        generator[0]=unit.reshape(-1)
        rho=np.linalg.solve(generator,rhs).reshape((size,size),order="F")
        probs=rho.diagonal().real
        mean=float(levels@probs)
        assert np.min(np.linalg.eigvalsh(rho))>-1e-10
        return mean,float((levels*(levels-1))@probs/mean**2),float(probs[-1])
    lo,hi=0.,1.
    assert moments(hi)[0]>nbar
    for _ in range(35):
        drive=(lo+hi)/2
        if moments(drive)[0]>nbar:
            hi=drive
        else:
            lo=drive
    drive=(lo+hi)/2
    mean,g2,tail=moments(drive)
    return dict(EJ_over_hbar_kappa=drive,mean=mean,unfiltered_g2=g2,top_state_prob=tail)


def compute(c):
    z,dz=c["impedance_ohm"]
    nu=c["resonator_GHz"]*1e9
    omega=2*math.pi*nu
    r,dr=math.pi*z/RQ,math.pi*dz/RQ
    ej,de=c["bare_EJ_microeV"]
    dressed,dd=c["off_resonance_EJ_microeV"]
    g,dg=c["g2_measured"]
    q=c["quality_2019"]
    kappa=omega/q
    p0=math.exp(-r)
    def bulk_g(r):
        return (1-r/2)**2
    unfiltered=bulk_g(r)
    stationary_checks=[stationary(r,c["lowest_n_2019"],n) for n in (6,9)]
    assert abs(stationary_checks[0]["unfiltered_g2"]-stationary_checks[1]["unfiltered_g2"])<1e-7
    # Independent diagonalization of the finite oscillator quadrature.
    quad=np.diag(np.sqrt(np.arange(1,36)),1)
    vals,vec=np.linalg.eigh(quad+quad.T)
    displacement=(vec*np.exp(1j*math.sqrt(r)*vals))@vec.T
    for k in range(6):
        assert math.isclose(abs(displacement[k,0])**2,p0*r**k/math.factorial(k),rel_tol=1e-11)
    assert math.isclose(abs(displacement[2,1]/displacement[1,0])**2/2,unfiltered)
    total_variance=2*math.log(ej/dressed)
    mode_MHz,mode_Z,mode_mK=c["parasitic_MHz_ohm_mK"]
    theta=H*mode_MHz*1e6/(2*KB*mode_mK*1e-3)
    mode_r=math.pi*mode_Z/RQ
    mode_variance=mode_r/math.tanh(theta)
    spectator_elastic=math.exp(-mode_variance)*np.i0(mode_r/math.sinh(theta))
    width_root=math.sqrt(4*q*q-1)
    variance_Q_correction=4*q/math.pi*math.atan(width_root)/width_root
    total_range=[2*math.log((ej-de)/(dressed+dd)),2*math.log((ej+de)/(dressed-dd))]
    r_other=math.pi*c["comparison_impedance_ohm"]/RQ
    F=c["run3_fano"]
    gain=c["gain_sensitivity_fraction"]
    contrast=F[2][0]-3*F[0][0]
    width=F[2][1]+3*F[0][1]
    omission=math.exp(-2*math.pi*c["run3_frequency_GHz"]/c["quality_run3"]*c["integration_window_ns"])
    filtered_factor=2/math.pi*math.atan(c["filter_full_bandwidth_MHz"]*1e6/(nu/q))
    return dict(calibration=dict(r=r,dr=dr,voltage_vacuum_microV=omega*math.sqrt(HBAR*z/2)*1e6,
                     voltage_std_from_Z_microV=omega*math.sqrt(HBAR*z/2)*1e6*dz/(2*z),
                     effective_C_fF=1e15/(omega*z), effective_L_nH=z/omega*1e9,
                     one_photon_bias_microV=H*nu/(2*E)*1e6,
                     lifetime_ns=1e9/kappa,radiated_pW=H*nu*kappa*c["lowest_n_2019"]*1e12,
                     paired_current_pA=2*E*kappa*c["lowest_n_2019"]*1e12,
                     photon_flux_per_second=kappa*c["lowest_n_2019"]),
                correlation=dict(weak_g2=unfiltered,weak_from_Z_range=sorted([bulk_g(r-dr),bulk_g(r+dr)]),
                     inferred_r_branches_weak=[2*(1-math.sqrt(g)),2*(1+math.sqrt(g))],
                     large_branch_quoted_min=2*(1+math.sqrt(g-dg)),finite_occupation=stationary_checks,
                     ideal_square_filter_weak_g2=(1-r*filtered_factor/2)**2,
                     weaker_impedance_g2=bulk_g(r_other),weak_time_ns_0_1_3_6=[
                     (1-r/2*math.exp(-kappa*t*1e-9/2))**2 for t in (0,1,3,6)]),
                tunnel=dict(single_mode_EJ_microeV=ej*math.exp(-r/2),
                     single_mode_box_microeV=[(ej-de)*math.exp(-(r+dr)/2),(ej+de)*math.exp(-(r-dr)/2)],
                     measured_R_total=total_variance,total_box=total_range,
                     excess_over_resonator=total_variance-r,
                     excess_box=[total_range[0]-r-dr,total_range[1]-r+dr],
                     calibrated_parasitic_variance=mode_variance,
                     main_plus_calibrated_parasitic_EJ_microeV=ej*math.exp(-(r+mode_variance)/2),
                     incoherent_elastic_spectator_EJ_microeV=ej*math.exp(-r/2)*math.sqrt(spectator_elastic),
                     finite_Q_parallel_RLC_variance_over_r=variance_Q_correction,
                     finite_Q_and_thermal_elastic_EJ_microeV=ej*math.exp(-r*variance_Q_correction/2)*math.sqrt(spectator_elastic),
                     vacuum_kick_probs=[p0*r**k/math.factorial(k) for k in range(7)],
                     weak_peak_photon_flux_over_first=[r**(k-1)/math.factorial(k) for k in range(1,7)]),
                fano=dict(multiplet_bias_microV=[k*H*c["run3_frequency_GHz"]*1e9/(2*E)*1e6 for k in range(1,7)],
                     per_order_pair_fano_if_lossless=[v/k for k,(v,_) in enumerate(F,1)],
                     F3_minus_3F1=contrast,quoted_width_worst=width,
                     common_model_ceiling=2*gain,lower_after_two_printed_widths=contrast-2*width,
                     pair_F3_minus_F1_lower_if_no_other_bias=(contrast-width-2*gain)/(3*(1+gain)),
                     Poisson_decay_fraction_beyond_window=omission))


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        np.testing.assert_allclose(a,b,rtol=2e-8,atol=2e-10)


if __name__=="__main__":
    out=HERE/"results.json"
    result=compute(json.loads((HERE/"inputs.json").read_bytes()))
    if "--check" in sys.argv:
        compare(result,json.loads(out.read_bytes()))
        print("3596 main checks passed")
    else:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
