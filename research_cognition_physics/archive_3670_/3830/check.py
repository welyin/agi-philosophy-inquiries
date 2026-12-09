"""One double well for all fillings; no fitted splitting for the multi-ion spectra."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf8"))


def well_terms(x, eta, coeff, center_sq, cutoff_sq, wall):
    u=x*x-center_sq
    z=np.maximum(cutoff_sq-x*x,0.)
    potential=coeff*u**2+wall*z**4
    gradient=4*coeff*x*u-8*wall*x*z**3
    curvature=4*coeff*(3*x*x-center_sq)+wall*(48*x*x*z*z-8*z**3)
    separation=x[:,None]-x[None,:]
    np.fill_diagonal(separation,np.inf)
    inverse=1/abs(separation)
    coupled=2*eta*inverse**3
    energy=potential.sum()+eta*inverse.sum()/2
    gradient-=eta*(np.sign(separation)*inverse**2).sum(axis=1)
    hessian=np.diag(curvature+coupled.sum(axis=1))-coupled
    return energy,gradient,hessian


def equilibrium(count, eta, coeff, center_sq, cutoff_sq, wall, freq):
    local = np.linspace(-.09,.09,count) if count>1 else np.array([0.])
    x=np.r_[local-.5,local+.5]
    for _ in range(80):
        energy,grad,hess=well_terms(x,eta,coeff,center_sq,cutoff_sq,wall)
        step=np.linalg.solve(hess,grad)
        if np.max(abs(step))<1e-13:
            break
        t=1.
        for _ in range(60):
            test=x-t*step
            if np.all(np.diff(test)>0) and well_terms(test,eta,coeff,center_sq,cutoff_sq,wall)[0]<=energy+2e-15:
                break
            t*=.5
        else:
            raise RuntimeError("equilibrium step failed")
        x=test
    _,grad,hess=well_terms(x,eta,coeff,center_sq,cutoff_sq,wall)
    assert np.max(abs(grad))<1e-10
    assert np.max(abs(x+x[::-1]))<1e-10
    eig=np.linalg.eigvalsh(hess)
    assert min(eig)>0
    modes=freq*np.sqrt(eig)
    return dict(positions_d=x.tolist(),low_pair_kHz=modes[:2].tolist(),split_kHz=modes[1]-modes[0])


def run(c):
    ca,be,constants=c["ca"],c["be"],c["constants"]
    f=ca["trap_frequency_kHz"]
    d=ca["trap_distance_um"]*1e-6
    mass=ca["mass_u"]*constants["u_kg"]
    eta=constants["coulomb_Nm2_C2"]*constants["charge_C"]**2/(mass*(2*math.pi*f*1e3)**2*d**3)
    cutoff=c["local_shape_test"]["cutoff_x_squared"]
    rows={}
    for wall in c["local_shape_test"]["barrier_coefficients"]:
        rows[str(wall)]=[equilibrium(n,eta,.5,.25,cutoff,wall,f) for n in ca["counts_per_well"]]
    adjusted_coeff=(1-2*eta)/2
    adjusted_center=.25-eta/(2*adjusted_coeff)
    alternate=[equilibrium(n,eta,adjusted_coeff,adjusted_center,cutoff,0.,f)["split_kHz"]
               for n in ca["counts_per_well"]]
    assert abs(rows["0"][0]["split_kHz"]-rows["3"][0]["split_kHz"])<1e-10
    rate=be["one_quantum_frequency_MHz"]/be["thermal_frequency_MHz"]
    predicted=2*be["thermal_swap_us"]*rate
    measured=be["one_quantum_full_period_us"]
    anchor=ca["spectral_split_kHz"][0]
    err=ca["reported_halfwidth_kHz"][0]
    return dict(eta=eta,calcium=rows,paired_coordinate_interpretation_kHz=alternate,
                measured_spectrum_predicts_single_swap_us=[500/(anchor+err),500/(anchor-err)],
                computed_ca_single_swap_us=500/rows["0"][0]["split_kHz"],
                beryllium=dict(predicted_full_period_us=predicted,measured_full_period_us=measured,
                                excess_us=measured-predicted,
                                separation_shift_if_only_cause_um=be["nominal_separation_um"]*((measured/predicted)**(1/3)-1),
                                propagated_interval_us=[2*(be["thermal_swap_us"]+k*be["thermal_swap_error_us"])*rate for k in (-1,1)]))


def tidy(v):
    if isinstance(v,dict):return {k:tidy(val) for k,val in v.items()}
    if isinstance(v,list):return [tidy(a) for a in v]
    return round(float(v),8)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    out=tidy(run(read("inputs.json")))
    if parser.parse_args().check:
        assert out==read("results.json")
    else:
        with (HERE/"results.json").open("x",encoding="utf8",newline="\n") as fp:
            fp.write(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out))
