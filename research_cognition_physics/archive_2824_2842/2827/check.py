from pathlib import Path
import argparse
import json
import math

import numpy as np


q=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text(encoding="utf8"))


def calculate():
    cfg=read(q/"inputs.json")
    point=read(q/cfg["source"])
    t01,t23,t13=np.arcsin(np.sqrt(point["mixing_sin2"]))
    c,s=np.cos(t01),np.sin(t01)
    c2,s2=np.cos(t23),np.sin(t23)
    c3,s3=np.cos(t13),np.sin(t13)
    ph=np.exp(1j*np.pi*point["dirac_phase_in_pi"])
    u=np.array([[c*c3,s*c3,s3/ph],
        [-s*c2-c*s2*s3*ph,c*c2-s*s2*s3*ph,s2*c3],
        [s*s2-c*c2*s3*ph,-c*s2-s*c2*s3*ph,c2*c3]],complex)
    np.testing.assert_allclose(u@u.conj().T,np.eye(3),atol=5e-15)
    p=point["central_momentum_eV"]
    m1=point["neutral_lightest_eV"]
    dm=np.array([0.,point["neutral_delta21_eV2"],point["neutral_delta31_eV2"]])
    w=dm/(np.hypot(p,np.sqrt(m1*m1+dm))+np.hypot(p,m1))
    common=math.pi/w[-1]
    # Work in the energy-degenerate three-lane transfer block and subtract
    # calibrated common phases BEFORE exponentiating. Direct GeV subtraction
    # would spuriously collapse all three eV-scale fine-frequency differences.
    v=u.conj().T
    def held(t_material,t_work):
        return v.conj().T@np.diag(np.exp(-1j*w*(t_material-t_work)))@v
    null=held(common,common)
    separated=held(3*common,2*common)
    np.testing.assert_allclose(null,np.eye(3),atol=1e-14)
    np.testing.assert_allclose(separated.conj().T@separated,np.eye(3),atol=1e-14)
    a,b=float(abs(separated[0,1])**2),float(abs(separated[1,0])**2)
    # Norm errors in each switch, relative frequency/synchronization, actual
    # joint readout; use trace distance after each norm-bounded implementation.
    row=2*cfg["amplitude_error_per_switch"]+math.pi*cfg["relative_differential_clock_error"]+cfg["reference_integrated_frequency_error_rad"]
    heat=[abs(1-2*x["population"])*(abs(a-b)-2*row)-2*cfg["readout_error"] for x in read(q/cfg["heat"])["rows"]]
    assert min(heat)>.01
    return dict(equal_clocks_max_transition=float(np.max(abs(null-np.eye(3)))**2),
        different_clocks_opposite_flavor=[a,b],returned_reference_except_free_phase=True,
        differential_clock_seconds=common*6.582119569e-16,declared_per_experiment_channel_error=row,
        old_thermal_gap_bounds=heat,energy_fine_spacing_eV=w.tolist(),
        exchange_width_in_coherent_channels=len(w),material_alone_midtime_rank_for_flat_input=3)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    d=calculate()
    out=q/"results.json"
    if args.check:
        old=read(out)
        for k,v in d.items():np.testing.assert_allclose(v,old[k],rtol=3e-12,atol=1e-14)
    else: out.write_text(json.dumps(d,indent=2)+"\n",encoding="utf8")
    print("2827: common-clock blind echo and differential-clock, energy-conserving return")
