"""Independent scalar dispersion and canonically normalized metric-photon bounds."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
D = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))


def empirical(gravity,alpha,me):
    c=D["constants"]["c_m_per_s"]
    hbar=D["constants"]["h_J_s"]/(2*math.pi)
    unit_e=D["constants"]["elementary_charge_C"]
    mp=math.sqrt(hbar*c/gravity)
    bound=math.sqrt(alpha)*mp/2
    g_e=gravity*me**2/(hbar*c)
    eps0=unit_e**2/(4*math.pi*alpha*hbar*c)
    q_over_m=math.sqrt(16*math.pi*eps0*gravity)
    lplanck=math.sqrt(hbar*gravity/c**3)
    out={
        "electron_gravitational_coupling":g_e,"alpha_max_for_me":4*g_e,
        "electron_coulomb_over_tensor_newton":alpha/g_e,
        "electron_charge_floor_in_GeV":bound*c*c/(1e9*unit_e),
        "mass_floor_over_electron_mass":bound/me,
        "required_Gstar_over_measured_G":alpha/(4*g_e),
        "radius_from_charge_in_m_for_n1":2*lplanck/math.sqrt(alpha),
        "radius_floor_from_mass_in_m_for_n1":hbar/(me*c),
        "max_charge_mass_in_C_per_kg":q_over_m,
        "ordinary_electron_charge_mass_in_C_per_kg":unit_e/me,
    }
    assert math.isclose(out["radius_floor_from_mass_in_m_for_n1"]/out["radius_from_charge_in_m_for_n1"],bound/me)
    assert math.isclose((unit_e/me)/q_over_m,bound/me)
    m=D["magnetic_holdout"]
    out["max_cyclotron_Hz_at_conservative_field"]=q_over_m*m["conservative_B_ceiling_T"]/(2*math.pi)
    out["measured_band_lower_over_max_frequency"]=m["conservative_RF_floor_Hz"]/out["max_cyclotron_Hz_at_conservative_field"]
    return {k:float(f"{v:.10g}") for k,v in out.items()}


def projections(metric,charge,generator,mass2):
    norm=charge @ np.linalg.solve(metric,charge)
    projected=(charge @ generator)**2/(generator @ metric @ generator)
    root=np.linalg.cholesky(metric)
    all_component_norm=np.linalg.norm(np.linalg.solve(root,charge))**2
    assert math.isclose(norm, all_component_norm,rel_tol=1e-10)
    return [norm,projected,projected/(mass2+norm)]


def run():
    c=D["constants"]
    observed=empirical(c["G_m3_per_kg_s2"],c["alpha"],c["electron_mass_kg"])
    # Rectangular input scan; no independence assumption or joint statistical CL.
    low=empirical(c["G_m3_per_kg_s2"]+5*c["G_sigma"],c["alpha"]-5*c["alpha_sigma"],
                  c["electron_mass_kg"]+5*c["electron_mass_sigma"])
    geom=D["nonorthogonal_test"]
    h,n,v,s=[np.asarray(geom[k],dtype=float) for k in ["metric","charge_covector","photon_generator","change_of_integral_basis"]]
    mu=geom["higher_dimensional_mass_squared"]
    ex=projections(h,n,v,mu)
    transformed=projections(s.T@h@s,s.T@n,np.linalg.solve(s,v),mu)
    np.testing.assert_allclose(ex,transformed,rtol=1e-12)
    # Higher-dimensional nonnegative mass and perpendicular components only dilute charge.
    assert math.isclose(ex[0],22/7) and math.isclose(ex[1],1/8)
    saturate=projections(h,n,np.linalg.solve(h,n),0)[2]
    assert abs(saturate-1)<1e-12
    rng=np.random.default_rng(3184)
    for dim in [1,2,3,6,12]:
        for _ in range(24):
            basis=rng.normal(size=(dim,dim))
            metric=basis.T@basis+np.eye(dim)/3
            charge=rng.integers(-9,10,size=dim).astype(float)
            if not np.any(charge):
                charge[0]=1
            hmass=rng.uniform(0,1)
            assert projections(metric,charge,rng.normal(size=dim),hmass)[2]<1+1e-12
            assert abs(projections(metric,charge,np.linalg.solve(metric,charge),0)[2]-1)<1e-11
    return {"round":3184,"observed":observed,"easiest_five_printed_error_box_mass_ratio":low["mass_floor_over_electron_mass"],
            "nonorthogonal_two_torus":{"norm_internal_momentum_squared":"22/7","observable_projection_squared":"1/8",
                    "actual_fraction_of_mass_charge_ceiling":"7/344","saturation_with_aligned_generator_massless_bulk":round(saturate,10)},
            "neutral_zero_mode_unstabilized_volume_Gcav_over_Gstar":{str(d):round(1+d/(d+2),8) for d in [1,2,3,6,12]},
            "tested_metric_direction_cases":120}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    output=HERE/"results.json"
    if args.check:
        assert json.loads(output.read_text(encoding="utf-8"))==result
        print("3184 OK: torus normalizations, electron mass floor and independent cyclotron bound")
    else:
        output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")

