"""Coherent finite bond-energy instruments. All outputs count attempts before arm selection."""
import argparse
import hashlib
import json
from pathlib import Path
import math

import numpy as np


HERE = Path(__file__).resolve().parent
EYE = np.eye(9)
CENTRE = np.exp(2j*np.pi/3)


def ket(angles):
    return np.diag(np.exp(1j*angles)).reshape(9)/np.sqrt(3)


def low_filter(projector):
    # Neutral pointer |+>; path-controlled evolution by -gP for pi hbar/g; read |->
    energies, states = np.linalg.eigh(-projector)
    propagator = (states*np.exp(-1j*np.pi*energies)) @ states.conj().T
    return (EYE-propagator)/2


def loop(m, direction, thermal_weight):
    delta = 2*np.pi/(3*m)
    phases = [np.zeros(3)]
    for generator in direction:
        for _ in range(m):
            phases.append(phases[-1] + delta*np.array(generator))
    states = [ket(x) for x in phases]
    projectors = [np.outer(state,state.conj()) for state in states]
    p0 = projectors[0]
    assert np.linalg.norm(projectors[-1]-p0)<1e-12
    def active(visits):
        product = EYE
        for proj in visits:
            product = low_filter(proj) @ product
        return product
    forward = active(projectors[1:])
    backward = active(list(reversed(projectors[:-1])))
    b = (1+2*math.cos(delta))/3
    a = b**(2*m)
    def observe(k, rho):
        z = np.trace(k @ rho @ p0)
        surviving = (np.trace(k @ rho @ k.conj().T)+np.trace(p0@rho)).real/2
        return z, surviving
    z, success = observe(forward,p0)
    zr, _ = observe(backward,p0)
    assert abs(z-a*CENTRE)<1e-12 and abs(zr-z.conjugate())<1e-12
    rho = p0*thermal_weight + (EYE-p0)*(1-thermal_weight)/8
    wt, rate = observe(forward,rho)
    assert abs(wt-thermal_weight*z)<1e-12
    dark_extra=(1-thermal_weight)/16 * (1-b*b)*b**(4*m-2)
    assert abs(rate-thermal_weight*success-dark_extra)<1e-12
    if abs(z)>1e-12:
        # Use arbitrary fixed complex scalar gains for each physical setting.
        tags = np.arange(2*m)
        gains = .985*np.exp(1j*np.sin(tags+.37))
        common = -.44j*np.prod(gains)*gains[0].conjugate()**(2*m)
        compared = (z*common)*(zr*common).conjugate()
        assert abs(compared/abs(compared)-CENTRE**2)<1e-12
    # A shortest competing lift has identical projectors at all the sampled instants.
    alternate=np.array([delta-4*np.pi/3, 2*np.pi/3-delta, 2*np.pi/3])
    assert abs(sum(alternate)) < 1e-12
    assert np.max(abs(np.exp(1j*alternate)-CENTRE*np.exp(1j*delta*np.array(direction[0]))))<1e-12
    return dict(step_overlap=b, active_success=a*a, amplitude_length=a,
                all_low_rate_pure_balanced_paths=success,
                pure_conditional_fringe_visibility=a/success,
                forward_minus_reverse_sine_unconditional=2*z.imag,
                thermal_preselection_all_low=thermal_weight*success,
                thermal_no_preselection_all_low=rate,
                thermal_no_preselection_sine_fringe=wt.imag,
                thermal_extra_incoherent_success_probability=dark_extra,
                strict_max_step_length_for_unique_lift_rad=np.max(np.abs(alternate)))


def optics(cfg):
    a = cfg["matoso_2016"]["shift_deg_with_printed_error_in_dims_2_3_4"]
    raw = cfg["matoso_2019"]["fits_initial_final_in_dims_2_3_4"]
    b = [(end[0]-start[0], end[1]+start[1]) for start,end in raw]
    def cross(rows):
        prediction = (rows[0][0]+2*rows[2][0])/3
        width = (rows[0][1]+2*rows[2][1])/3
        return {"qutrit_affine_prediction_from_other_dimensions_deg":prediction,
                "prediction_box_half_width_deg":width,"measured_qutrit_shift_deg":rows[1][0],
                "residual_deg":rows[1][0]-prediction,
                "residual_box_half_width_deg":rows[1][1]+width}
    v, err = cfg["matoso_2019"]["qutrit_contrasts_start_mid_end"][1]
    return {"2016":cross(a),"2019":cross(b),
            "2019_midpoint_ideal_phase_min_population_TV_if_no_coherent_background":(v-err)/np.sqrt(3),
            "2019_midpoint_min_arm_phase_error_deg_if_uniform_and_no_coherent_background":
                np.degrees(2*np.arcsin((v-err)/2))}


def stable(obj):
    if isinstance(obj,dict):
        return {key:stable(value) for key,value in obj.items()}
    v = round(float(obj),11)
    return v if v else 0.0


def calculate():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    prev = json.loads((HERE.parent/"../archive_2034_2066/2062/results.json").read_bytes())
    assert abs(prev["singlet_equilibrium"]-5/21)<1e-10
    assert json.loads((HERE.parent/"2070/results.json").read_bytes())["dimension"]==3
    return {"finite_instruments":{str(m):loop(m,cfg["directions"],5/21)
                                   for m in cfg["subdivisions_per_segment"]},
            "publication_cross_checks":optics(cfg)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=stable(calculate())
    target=HERE/"results.json"
    if args.check:
        assert json.loads(target.read_bytes())==result
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
