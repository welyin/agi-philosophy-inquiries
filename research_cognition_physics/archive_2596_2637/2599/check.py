"""Deformation interferometer, bond impulses and finite-mass reaction on the same old field."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
T = 4.5
DITHER = 0.04
STOP = 3.0
WIDTH = 0.018
MASS = 500000.0


def figure(x):
    x = round(float(x), 9)
    return x if x else 0.0


def kinetic(bottom):
    h = np.zeros((6,6))
    read = lambda e: 1+min(abs(e),2)
    for i,e in enumerate(bottom):
        h[i+1,i+1]=h[i,i]+(1-2*e)/2
        h[i,i+1]=h[i+1,i]=(read(e)+read(e-1))/2
    return h


def state(h):
    w,v=np.linalg.eigh(h)
    return v@(np.exp(-1j*T*w)*v[0,:])


def occupied_time(h):
    w,v=np.linalg.eigh(h)
    gaps=w[:,None]-w[None,:]
    integral=T*np.exp(-0.5j*T*gaps)*np.sinc(T*gaps/(2*np.pi))
    amplitudes=v*v[0,:]
    return np.einsum("ja,ab,jb->j",amplitudes,integral,amplitudes).real


def outcomes(h,gradient):
    # Exact Frechet derivative at zero; sinc also covers degenerate levels.
    e,v=np.linalg.eigh(h)
    de=e[:,None]-e[None,:]
    divided=-1j*T*np.exp(-0.5j*T*(e[:,None]+e[None,:]))*np.sinc(T*de/(2*np.pi))
    da=v@((divided*(v.T@np.diag(gradient)@v))@v[0,:])
    amps=state(h)
    return np.imag(amps.conj()*da)


def meter_error(norm):
    # Initial minimum-uncertainty Gaussian. Bound the difference from the clamped impulse.
    pwidth=1/(2*WIDTH)
    dynamic=norm**2*(WIDTH*T*T+pwidth*T**3/(3*MASS))
    slope=norm*(WIDTH**2*T+pwidth**2*T**3/(3*MASS**2))/STOP**2
    return dynamic+slope


def returned_work_store():
    duration=1.5
    width=T-duration
    coupling=np.pi/(2*duration)
    gamma=1/16
    ans={}
    for early in (True, False):
        def amplitude(u):
            generator=np.array([[0.,coupling],[coupling,gamma*u]])
            e,v=np.linalg.eigh(generator)
            outgoing=(v@(np.exp(-1j*duration*e)*v[0,:]))[1]
            return outgoing*(np.exp(-1j*width*gamma*u) if early else 1)
        impulse=-gamma*(duration/2+(width if early else 0))
        predicted=np.imag(np.conj(amplitude(-DITHER))*amplitude(DITHER))/(2*DITHER)
        assert abs(amplitude(0))**2>1-1e-12 and abs(predicted-impulse)<1e-4
        ans["early" if early else "late"]={"work_store_initial_final":[8,9],
               "time_integral_of_final_level":duration/2+(width if early else 0),
               "local_impulse_in_hbar_over_ell":figure(impulse),
               "full_transfer_selected_branch_dither":figure(predicted)}
    return ans


def sample(row):
    b=np.array(row["bottom_signed_field"])
    upper=np.array(list(map(int,row["upper_occupation"])))
    h=kinetic(b)
    ptime=occupied_time(h)
    assert abs(sum(ptime)-T)<1e-11
    bonds=-(1-2*b)*np.array([sum(ptime[i+1:]) for i in range(5)])/64
    data={}
    for key,c in (("cos",np.cos(2*np.pi*np.arange(5)/5)),
                  ("sin",np.sin(2*np.pi*np.arange(5)/5))):
        grad=np.r_[0,np.cumsum(c*(1-2*b))]/64
        idle=float(c@(upper+b*b))/64
        total=grad+idle
        by_port=outcomes(h,grad)
        relative=float(c@bonds)
        assert abs(by_port.sum()-relative)<1e-11
        amp_plus=state(h+np.diag(grad)*DITHER)
        amp_minus=state(h-np.diag(grad)*DITHER)
        overlap=np.vdot(amp_minus,amp_plus)
        estimate=float(overlap.imag/(2*DITHER))
        norm=max(abs(grad))
        fd_bound=(2*T*norm)**3*DITHER**2/12
        assert abs(estimate-relative)<=fd_bound+1e-13
        direct=np.linspace(0,T,4096,endpoint=False)+T/8192
        w,v=np.linalg.eigh(h)
        population=abs((v[0,:]*np.exp(-1j*direct[:,None]*w))@v.T)**2
        midpoint=float(-T*np.mean(population@grad))
        assert abs(midpoint-relative)<1e-6
        total_impulse=relative-T*idle
        error=meter_error(float(max(abs(total))))+meter_error(abs(idle))
        data[key]={"clamped_active_minus_idle_impulse":figure(relative),
                   "static_idle_impulse":figure(-T*idle),
                   "clamped_total_of_registered_active_material":figure(total_impulse),
                   "finite_mass_error_for_actual_active_minus_idle":figure(error),
                   "weighted_phase_contributions_all_exits":list(map(figure,by_port)),
                   "two_position_comparison_imag_overlap":figure(overlap.imag),
                   "two_position_estimate":figure(estimate),
                   "finite_dither_error_bound":figure(fd_bound),
                   "time_midpoint_independent_estimate":figure(midpoint)}
    return {"upper_occupation":row["upper_occupation"],"bottom_signed_field":list(map(int,b)),
            "signed_change_of_five_bond_impulses":list(map(figure,bonds)),"mode":data}


def run():
    previous=json.loads((HERE.parent/"../archive_2561_2595/2595/results.json").read_text(encoding="utf-8"))
    rows=[sample(row) for row in previous["rows"] if row["successful_step_heat_debit_Delta"]==4]
    assert len(rows)==2
    strongest={}
    for key in ("cos","sin"):
        x,y=(r["mode"][key] for r in rows)
        difference=abs(x["clamped_active_minus_idle_impulse"]-y["clamped_active_minus_idle_impulse"])
        errors=x["finite_mass_error_for_actual_active_minus_idle"]+y["finite_mass_error_for_actual_active_minus_idle"]
        strongest[key]={"difference":figure(difference),"sum_finite_mass_error_bounds":figure(errors)}
    assert any(val["difference"]>val["sum_finite_mass_error_bounds"] for val in strongest.values())
    counter=-T*(1-math.cos(2*math.pi/5))/32
    return {"model_only":True,"original_A_C_exchange_with_strained_work_store":returned_work_store(),
            "input_rows_from_round_2595":rows,"window_hbar_over_J":T,
            "strain_harmonic_index":1,"wave_number_in_inverse_ell":figure(2*math.pi/55),
            "momentum_units":"hbar/ell for mode conjugate impulse","two_sample_separation":strongest,
            "additional_pair_prestress_cos_impulse_at_origin":figure(counter),
            "physical_strain_setting_in_ell_for_positive_comparison":figure(STOP*math.atanh(DITHER/STOP)),
            "resolution_inputs":{"meter_mass_in_hbar_squared_over_J_ell_squared":MASS,"meter_width_in_ell":WIDTH,
                                 "meter_initial_momentum_sd_in_hbar_over_ell":figure(1/(2*WIDTH))}}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=run()
    body=json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2)+"\n"
    path=HERE/"results.json"
    if args.check:
        if result!=json.loads(path.read_text(encoding="utf-8")):
            raise SystemExit("2599 finite-source reference changed")
    else:
        path.write_text(body,encoding="utf-8")
    print("2599 primary",hashlib.sha256(body.encode()).hexdigest()[:12])
