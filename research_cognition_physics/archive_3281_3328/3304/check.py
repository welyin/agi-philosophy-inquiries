"""On-shell Coulomb stress and photon/graviton quadrupole rates in one two-body action."""
import argparse
from fractions import Fraction as F
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent


def radial(n, power):
    # Variable s=r/a, initial 3d. The common factor gives normalized spherical harmonics.
    final = [(1,0)] if n==1 else [(2,0),(-1,1)]
    norm = (2 if n==1 else 1/(2*math.sqrt(2))) * (2/3)**1.5 * (2/3)**2 / math.sqrt(720)
    decay = F(1,n) + F(1,3)
    integral = sum(coef*math.factorial(power+i+2)/decay**(power+i+3) for coef,i in final)
    return integral, norm


def compute(cfg):
    c=cfg["SI_c"]; hbar=cfg["SI_h"]/(2*math.pi)
    alpha=cfg["alpha"]; ge=cfg["SI_G"]; coulomb=alpha*hbar*c
    me=cfg["electron_kg"]
    cases={"hydrogen":cfg["proton_in_electron_masses"],"deuterium":cfg["deuteron_in_electron_masses"],
           "muonium":cfg["muon_in_electron_masses"], "positronium":1.}
    split={}
    for n in (1,2):
        w=(F(1,n*n)-F(1,9))/2
        efrac=2*radial(n,1)[0]/(w*w*radial(n,4)[0])
        split[str(n)]={"Coulomb_stress_fraction_of_signed_amplitude":str(efrac),
                       "kinetic_fraction":str(1-efrac)}
    assert [split[str(n)]["Coulomb_stress_fraction_of_signed_amplitude"] for n in (1,2)]==["1/5","7/8"]
    out={}
    for name,heavy in cases.items():
        mu=me*heavy/(1+heavy)
        charge_ratio=(1-heavy)/(1+heavy) # electron negative, partner positive; Qeff/e
        bohr=hbar/(mu*c*alpha)
        records=[]
        for n in (1,2):
            omega=mu*c*c*alpha**2*(1/n**2-1/9)/(2*hbar)
            integrated,norm=radial(n,4)
            radial_si=float(integrated)*norm*bohr**2
            norm2=2*radial_si**2/15
            gravity=2*ge*mu**2*omega**5*norm2/(5*hbar*c**5)
            light=coulomb*charge_ratio**2*omega**5*norm2/(10*hbar*c**5)
            if light:
                expected=4*ge*mu**2/(coulomb*charge_ratio**2)
                assert math.isclose(gravity/light,expected,rel_tol=3e-15)
            records.append({"n_final":n,"frequency_Hz":omega/(2*math.pi),"electric_E2_per_s":light,
                            "tensor_quadrupole_per_s":gravity,
                            "rate_ratio_tensor_over_E2":gravity/light if light else None})
        out[name]=records
    refs=cfg["calculated_reference_electric_rates_H_Jitrik_Bunge"]
    calc=[r["electric_E2_per_s"] for r in out["hydrogen"]]
    assert all(abs(x/y-1)<.004 for x,y in zip(calc,refs))
    assert out["positronium"][0]["electric_E2_per_s"]==0
    return {"transition_amplitudes":split, "species":out,
            "kinetic_only_rate_ratio_after_calibrating_on_1s":str((F(1,8)/F(4,5))**2),
            "relative_H_E2_differences_to_evaluation":[x/y-1 for x,y in zip(calc,refs)]}


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check",action="store_true")
    path=HERE/"results.json"
    out=compute(json.loads((HERE/"inputs.json").read_bytes()))
    if ap.parse_args().check:
        assert json.loads(path.read_bytes())==out
        print("3304 Coulomb stress, two-line holdout and atomic quadrupole rates verified")
    else:
        path.write_text(json.dumps(out, indent=2, allow_nan=False)+"\n", encoding="utf8")
