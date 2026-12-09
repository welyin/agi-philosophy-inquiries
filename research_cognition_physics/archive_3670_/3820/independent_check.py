"""Late field and coincidence-weighted clamp force for two pure chirped pointers."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def run():
    cfg=read(HERE/"independent_inputs.json")
    parent=read(HERE/cfg["main"])
    network=read(HERE/parent["network"])
    readout=read(HERE/parent["readout"])
    shear=read(HERE/parent["shear"])
    voltage=read(HERE/parent["port_model"])
    fraction=read(HERE/parent["electron"])["one_e_charge_relative_to_original"]
    gate=read(HERE/parent["gate"])
    temperature=read(HERE/readout["gate_definition"])["thermal_K"]
    sigma=readout["band_limited_pointer_independent_gaussian_sd_rad"]
    chi=cfg["symmetric_QP_covariances"]
    assert chi[0]==-chi[1] and chi[0]!=0
    pvar=(.25+chi[0]**2)/sigma**2
    np.testing.assert_allclose(sigma**2*pvar-chi[0]**2,.25)
    h,kb,f0=network["Planck_Js"],network["Boltzmann_J_per_K"],network["f0_Hz"]
    z,ell,L=shear["z0"],shear["ell_m"],network["cells_per_axis"]
    tau_ns=500/gate["single_e_conditional_gap_MHz"]
    delay_ns=cfg["advance_of_second_quadrature_ps"]/1000
    windows=parent["mechanical_windows_ns"]
    samples=[(50.,60.),(100.,150.),(50.,150.)]
    assert [list(x) for x in samples]==windows
    obs=np.zeros((len(chi),len(windows)))
    # Independently evaluate the first 10 ns window by numerical integration.
    trap_grid=np.linspace(*windows[0],20001)
    trap=np.zeros(len(chi))
    variance=sigma**2
    common_cov=0.
    retard=0.
    field_energy=0.
    uniform_cov=0.
    shear_matrix=np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,0.]])*shear["neutral_shear_slope"]
    seen=0

    def averaged(w,lo,hi):
        return np.exp(1j*w*(lo+hi)/2)*np.sinc(w*(hi-lo)/(2*math.pi))

    for index in itertools.product(range(L),repeat=3):
        if not any(index):
            continue
        angle=2*math.pi*np.array(index)/L
        d=np.exp(1j*angle)-1
        K=np.cross(d,np.eye(3)).T
        eig,U=np.linalg.eigh(K.conj().T@np.diag(1+network["lambda"]*abs(d)**2)@K)
        nu=np.sqrt(eig[1:])
        keep=(nu*f0*1e-9<=voltage["cutoff_GHz"]+1e-9)
        nu=nu[keep]
        if not len(nu):
            continue
        seen+=len(nu)
        U=U[:,1:][:,keep]
        v=U[0].conj()/L**1.5
        frequency=nu*f0
        omega=2*math.pi*frequency*1e-9
        theta=omega*tau_ns
        therm=1/np.tanh(h*frequency/(2*kb*temperature))
        weights=fraction**2*z/nu*abs(v)**2*(1-np.cos(theta))
        variance+=np.dot(weights,therm)
        common_cov+=np.dot(weights,therm*np.cos(omega*delay_ns))
        retard-=2*np.dot(weights,np.sin(omega*delay_ns))
        # Two independent meters, equal energy increment per meter by translation.
        field_energy+=2*h*np.dot(frequency,weights)*pvar
        uniform_cov+=h*f0*z*fraction**2*np.dot(abs(v)**2,2*(1-np.cos(theta))*(therm**2/4+chi[0]**2))
        spatial=v.conj()[:,None]*(U.conj().T@shear_matrix@U)*v[None,:]
        for i,c in enumerate(chi):
            amp=(np.exp(1j*theta)-1)*(c-.5j*therm)
            for j,(lo,hi) in enumerate(windows):
                terms=(np.outer(amp,amp)*averaged(omega[:,None]+omega[None,:],lo,hi)
                      +np.outer(amp,amp.conj())*averaged(omega[:,None]-omega[None,:],lo,hi)).real/2
                obs[i,j]+=float((spatial*terms).sum().real)
            curve=(amp[:,None]*np.exp(1j*omega[:,None]*trap_grid)).real
            curve=np.einsum("ik,ij,jk->k",curve,spatial.real,curve)
            trap[i]+=(curve.sum()-(curve[0]+curve[-1])/2)/(len(curve)-1)
    np.testing.assert_allclose(trap,obs[:,0],atol=1e-6,rtol=1e-3)
    obs*=-h*f0*fraction**2*1e18/(ell*variance)
    # Pressure for a strictly homogeneous H(X)=(1-X/ell)H(0) always uses H/ell.
    scaled_uniform=uniform_cov/ell/variance*1e18
    return {"in_band_modes":seen,"meter_Q_variance":sigma**2,"meter_P_variance":round(pvar,10),
            "variance_first_readout_rad2":round(variance,12),
            "equal_unconditional_excess_field_energy_J":float(f"{field_energy:.12g}"),
            "conditional_score_shear_aN":{"chirp_plus":np.round(obs[0],9).tolist(),
                                            "chirp_minus":np.round(obs[1],9).tolist(),
                                            "plus_minus_difference":np.round(obs[0]-obs[1],9).tolist()},
            "thermal_covariance_before_meter_kick_rad2":round(common_cov,12),
            "later_phase_susceptibility_to_first_meter_P":round(retard,12),
            "two_meter_readout_covariance_same_link_rad2_by_first_chirp":[round(common_cov+c*retard,12) for c in chi],
            "optional_uniform_scaling_equal_mean_excess_force_aN":round(field_energy/ell*1e18,9),
            "optional_uniform_scaling_equal_conditional_score_force_aN":round(scaled_uniform,9)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    path=HERE/"independent_results.json"
    if args.check:
        assert result==read(path)
    else:
        with path.open("x",encoding="utf8",newline="\n") as output:
            output.write(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(result))
