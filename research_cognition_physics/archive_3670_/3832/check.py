"""State-dependent stretch readout in a harmonic two-ion Coulomb crystal."""
import argparse
import json
import math
from decimal import Decimal, localcontext
from pathlib import Path

HERE = Path(__file__).resolve().parent


def high_precision_shift(epsilon):
    # Direct solution about the new minimum, preserving the tiny signal.
    with localcontext() as ctx:
        ctx.prec=58
        ep=Decimal(str(epsilon))
        x=Decimal(1)
        for _ in range(8):
            force=x-x**-2-3*ep*x**-4
            stiffness=1+2*x**-3+12*ep*x**-5
            x-=force/stiffness
        return float(x-1),float(((1+2*x**-3+12*ep*x**-5)/3).sqrt()-1)


def run(inp):
    cfg=inp["calibration"]
    const=inp["constants"]
    h=const["h"]
    hb=h/(2*math.pi)
    m=const["atomic_mass_u"]*const["u_kg"]-const["electron_kg"]
    C=const["Coulomb"]*const["e"]**2
    f=cfg["f_MHz"]*1e6
    omega=2*math.pi*f
    k=m*omega**2/2
    def spacing(frequency):
        return (2*C/(m*(2*math.pi*frequency)**2))**(1/3)
    r=spacing(f)
    r_reported=cfg["r_reported_um"]*1e-6
    ws=math.sqrt(3)*omega
    stiffness=3*k
    x0=math.sqrt(hb/(m*ws))
    reduced_compton=hb/(const["electron_kg"]*const["c"])
    amp_over_C=(const["g_reference"]*reduced_compton/2)**2
    target_gap=C*amp_over_C/r**3
    fit_gap=4*cfg["xi_mHz"]*1e-3*h
    def response(gap):
        force=3*gap/r
        delta_r=force/stiffness
        shift=delta_r/r
        exact=high_precision_shift(shift)
        assert max(abs(e/shift-1) for e in exact)<1e-11
        return dict(gap_over_h_mHz=gap/h*1000,force_N=force,delta_r_m=delta_r,
                    fractional_stretch_and_spacing_change=shift,delta_stretch_Hz=ws/(2*math.pi)*shift,
                    r_delta_r_m2=r*delta_r,
                    sudden_constant_force_amplitude_bound=2*force*x0/(hb*ws),
                    arbitrary_force_modulation_15s_amplitude_bound=force*x0*cfg["window_s"]/hb,
                    per_branch_ground_state_position_shots_for_one_SE=2*(x0/delta_r)**2)
    ratio=inp["distance_scan_ratio"]
    return dict(frequency_calibration=dict(spacing_um=r*1e6,
            spacing_interval_um=[spacing((cfg["f_MHz"]+v*cfg["df_MHz"])*1e6)*1e6 for v in (1,-1)],
            reported_interval_um=[cfg["r_reported_um"]+v*cfg["dr_reported_um"] for v in (-1,1)],
            difference_nm=(r-r_reported)*1e9,
            implied_frequency_for_reported_MHz=math.sqrt(2*C/(m*r_reported**3))/(2*math.pi*1e6),
            stretch_MHz=ws/(2*math.pi*1e6),stretch_stiffness_N_m=stiffness,relative_zero_point_nm=x0*1e9),
        magnetic_reference=response(target_gap),spin_fit_with_inverse_cube=response(fit_gap),
        distance_scan=dict(separation_change_ratio=1/ratio,stretch_frequency_change_ratio=ratio**-3.5),
        model_scope="Two cold axial eigenbranches, fixed calibration controls and no spin-dependent external gradient or additional actuator force.")


def stable(obj):
    if isinstance(obj,dict):
        return {k:stable(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return [stable(v) for v in obj]
    if isinstance(obj,float):
        return float(format(obj,".11g"))
    return obj


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    ans=stable(run(json.loads((HERE/"inputs.json").read_text(encoding="utf8"))))
    if p.parse_args().check:
        assert ans==json.loads((HERE/"results.json").read_text(encoding="utf8"))
    else:
        with (HERE/"results.json").open("x",encoding="utf8",newline="\n") as fp:
            fp.write(json.dumps(ans,indent=2)+"\n")
    print(json.dumps(ans))
