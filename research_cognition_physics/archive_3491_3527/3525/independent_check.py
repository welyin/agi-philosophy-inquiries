"""Two angular-momentum stores with separate radial strains, an external torque and heat."""
import argparse
import json
import math
from pathlib import Path


HERE=Path(__file__).resolve().parent


def calculate():
    f=.8
    inertia=1.25e38
    nu=44.054
    omega=2*math.pi*nu
    lag=2*math.pi*1e-6
    eta=inertia*f*(1-f)
    Ic,Is=inertia*f,inertia*(1-f)
    lc,ls=.6,1.1
    lines=[]
    for sign in (1,-1):
        w=sign*lag
        oc,os=omega-(1-f)*w,omega+f*w
        jc,js=Ic*oc,Is*os
        assert math.isclose(jc+js,inertia*omega,rel_tol=3e-16)
        def relative_energy(s):
            # Evaluate the energy relative to the unstrained synchronized sample, avoiding E0 subtraction.
            return (eta*w**2/2+jc**2/(2*Ic)*math.expm1(-2*lc*s)
                    +js**2/(2*Is)*math.expm1(-2*ls*s))
        step=1e-6
        force=lc*Ic*oc**2+ls*Is*os**2
        assert abs(-(relative_energy(step)-relative_energy(-step))/(2*step)/force-1)<1e-11
        lines.append({"lag_sign":sign,"visible_offset_Hz":-(1-f)*w/(2*math.pi),
                      "visible_jump_on_relock_Hz":(1-f)*w/(2*math.pi),
                      "heat_on_relock_J":eta*w*w/2,"nonhomologous_force_J":force,
                      "homologous_force_J":inertia*omega**2+eta*w*w})
    difference=4*eta*omega*lag*(ls-lc)
    assert math.isclose(lines[0]["nonhomologous_force_J"]-lines[1]["nonhomologous_force_J"],
                        difference,rel_tol=1e-7)
    a=2*math.pi*3.415e-15
    tau=30*86400
    torque=inertia*a
    w_inf=a*tau/f
    rows=[]
    for days in (15.,60.,180.):
        t=days*86400
        z=math.exp(-t/tau)
        w=w_inf*(1-z)
        lag_work=torque*(1-f)*w_inf*(t-tau*(1-z))
        heat=eta*w_inf**2/tau*(t-2*tau*(1-z)+tau*(1-z*z)/2)
        stored=eta*w*w/2
        assert math.isclose(heat+stored,lag_work,rel_tol=2e-14)
        rows.append({"days":days,"instantaneous_I_inferred_over_I":1/(1+(1-f)/f*z),
                     "window_I_inferred_over_I":a*t/(a*t+(1-f)*w),
                     "possible_visible_relock_Hz":(1-f)*w/(2*math.pi),
                     "lag_energy_J":stored,"accumulated_internal_heat_J":heat,
                     "less_emitted_than_locked_J":lag_work,
                     "locked_emission_J":torque*(omega*t-a*t*t/2)})
    return {"inputs":{"I_kg_m2":inertia,"I_visible_fraction":f,"mean_nu_Hz":nu,
                      "example_absolute_lag_Hz":1e-6,"radial_slopes_c_s":[lc,ls],
                      "common_torque_scale_Hz_per_s":3.415e-15,"relaxation_time_days":30},
            "fixed_total_J_and_energy_comparison":lines,"nonhomologous_force_difference_J":difference,
            "fraction_of_locked_nonhomologous_force":difference/(inertia*omega**2*(f*lc+(1-f)*ls)),
            "relative_release_jump_absolute":(1-f)*lag/omega,"torque_Nm":torque,
            "dynamical_windows":rows}


def verify(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            verify(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            verify(x,y)
    else:
        assert math.isclose(a,b,rel_tol=2e-10,abs_tol=1e-22)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=calculate()
    dest=HERE/"independent_results.json"
    if args.check:
        verify(out,json.loads(dest.read_text(encoding="utf-8")))
        print("3525 independent radial response, recoupling and energy budget verified")
    else:
        dest.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8")
