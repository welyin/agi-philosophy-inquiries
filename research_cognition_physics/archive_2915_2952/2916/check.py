"""Finite counterpropagating vacuum wave menus for a self-referenced cargo clock."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def interval_weights(first, second, relative_phase, ratio, cfg):
    """Integrated electric and magnetic Weyl contractions at the receiver (full cycles)."""
    scale=ratio**4
    common=first**2+second**2
    interferes=2*first*second*math.cos(relative_phase)
    return scale*np.array([common+interferes,common-interferes])


def sampled_weights(first, second, relative_phase, ratio, cfg, t0=0, t1=None):
    """Directly integrate tensor components with the calibrated finite receiver window."""
    omega=cfg["omega"]
    if t1 is None:
        t1=2*math.pi/omega
    x,w=np.polynomial.legendre.leggauss(96)
    t=(t1-t0)*x/2+(t1+t0)/2
    h=cfg["amplitude"]
    phase=ratio*omega*t+cfg["phase"]
    left=first*np.cos(phase)
    right=second*np.cos(phase+relative_phase)
    plus=np.diag([1.,-1.,0.])
    cross=np.zeros((3,3))
    cross[0,1]=cross[1,0]=1.
    amplitude=h*(ratio*omega)**2/2
    E=amplitude*(left+right)[:,None,None]*plus
    B=amplitude*(left-right)[:,None,None]*cross
    return cfg["size"]**3*(t1-t0)/2*np.array([w@np.einsum("tij,tij->t",tide,tide) for tide in (E,B)])


def calculate():
    cfg=read(HERE/"inputs.json")
    clock=read(HERE/cfg["clock_receipts"])
    guide=read(HERE/cfg["guide"])
    assert clock["whole_free_phase_difference"]==0 and guide["reference_hbar"]==1
    assert abs(clock["cargo_only_free_phase_difference"]+clock["reference_only_free_phase_difference"])<1e-14
    omega,size=cfg["omega"],cfg["size"]
    T=2*math.pi/omega
    I=size**3*cfg["amplitude"]**2*omega**4*T/4
    menu={"electric_standing":(1.,1.,0.,1.),"magnetic_standing":(1.,-1.,0.,1.),
          "one_wave":(1.,0.,0.,1.),"unequal_arms":(1.,cfg["holdout_relative_second_beam"],
              math.pi*cfg["holdout_phase_offset_pi"],1.),"magnetic_2omega":(1.,-1.,0.,2.)}
    V=cfg["probe_visibility"]
    rows={}
    for name,args in menu.items():
        weight=interval_weights(*args,cfg)
        integrated=sampled_weights(*args,cfg)
        np.testing.assert_allclose(integrated,I*weight,rtol=1e-12,atol=1e-21)
        phase=[float(integrated@lams) for lams in cfg["tidal_coefficient_examples"]]
        rows[name]={"weights_in_single_beam_units":weight.tolist(),"phases":phase,
                    "signed_port_probabilities":[(1+V*math.sin(p))/2 for p in phase]}
    for i in range(2):
        measured=np.array([rows[n]["phases"][i] for n in ("electric_standing","magnetic_standing")])
        lam=np.linalg.solve(4*I*np.eye(2),measured)
        np.testing.assert_allclose(lam,cfg["tidal_coefficient_examples"][i])
        for n in ["one_wave","unequal_arms"]:
            weights=np.array(rows[n]["weights_in_single_beam_units"])/4
            np.testing.assert_allclose(weights@measured,rows[n]["phases"][i])
    shorter={n:sampled_weights(*menu[n],cfg,t0=1.1,t1=8.2) for n in ("electric_standing","magnetic_standing","one_wave")}
    np.testing.assert_allclose(shorter["one_wave"],(shorter["electric_standing"]+shorter["magnetic_standing"])/4,rtol=1e-14)
    delta=cfg["dispersive_derivative_coefficient"]
    mu=cfg["tidal_coefficient_examples"][0][1]
    mu_shifted=mu-delta*(size*omega)**2
    old=mu_shifted+delta*(size*omega)**2
    new=mu_shifted+delta*(2*size*omega)**2
    np.testing.assert_allclose(old,mu)
    dispersive_gap=64*I*(new-mu)
    field_error=2*cfg["max_coefficient"]*cfg["relative_curvature_dose_error"]+cfg["relative_phase_model_remainder"]
    cal_error=cfg["relative_phase_read_error"]
    predictions={}
    for n in ("one_wave","unequal_arms"):
        amplification=sum(rows[n]["weights_in_single_beam_units"])/4
        center_bound=field_error+amplification*(field_error+cal_error)
        predictions[n]={"relative_error_for_true_holdout":center_bound,
                        "relative_prediction_plus_read_error":center_bound+cal_error}
    pdev=cfg["probability_bias"]+cfg["sampling_halfwidth"]
    vid=cfg["visibility_absolute_tolerance"]
    vmin=cfg["actual_visibility_lower"]-vid
    sin_max=math.sin(1e-4)
    raw=(2*pdev+vid*sin_max)/vmin
    phase_error=raw/math.sqrt(1-(sin_max+raw)**2)
    assert phase_error<I*cal_error
    required=math.log(12/cfg["family_error"])/(2*cfg["sampling_halfwidth"]**2)
    n=15*10**18
    assert n>required
    assert cfg["max_coefficient"]*64*I+dispersive_gap<1e-4
    assert guide["preparation_readout_probability_error"]>1000*max(
        abs(p-.5) for name,r in rows.items() if name!="magnetic_2omega"
        for p in r["signed_port_probabilities"])
    return {"T":T,"unit_dose":I,"omega_times_size":omega*size,"menus":rows,
            "one_wave_calibration_matrix_rank":1,"standing_calibration_matrix_rank":2,
            "conditional_true_phase_model_error_in_I":field_error,
            "operational_read_error":phase_error,"independent_launches_per_menu":n,
            "holdout_error_in_I":predictions,"dispersion":{"nondispersive_mu":mu,"shifted_mu":mu_shifted,
              "dispersive_mu_at_2omega":new,"second_frequency_phase_difference":dispersive_gap},
            "old_free_phase":clock["whole_free_phase_difference"],
            "old_guide_port_error":guide["preparation_readout_probability_error"]}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,int):
        return a==b
    return np.allclose(a,b,atol=1e-18,rtol=5e-8)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=calculate()
    if parser.parse_args().check:
        assert same(result,read(HERE/"results.json"))
        print("2916 flat recovery, standing-wave clocks, two holdouts, dispersion and precision checked")
    else:
        print(json.dumps(result,indent=2))
