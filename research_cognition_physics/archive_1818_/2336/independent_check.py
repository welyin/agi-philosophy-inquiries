"""A forward four-setting measurement of native three-leaf chirality after a common quench."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE=Path(__file__).resolve().parent


def num(x):
    return float(f"{float(np.real(x)):.10g}") if abs(x)>1.e-13 else 0.


def spectral(rho,h,obs):
    e,u=np.linalg.eigh(h)
    return ((u.conj().T@rho@u).T*(u.conj().T@obs@u)).ravel(),(e[:,None]-e[None,:]).ravel()


def run():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    original=runpy.run_path(str(HERE/cfg["six_spin_basis"]))["physical_basis"]()
    original[:,4]*=1j
    original=original.real
    pair=runpy.run_path(str(HERE/"check.py"))["exchange"]
    a,b=[original.T@pair(i,j)@original for i,j in [(0,2),(2,4)]]
    c=1j*(a@b-b@a)
    h0=cfg["gap_in_J"]*np.diag([0.,2,2,2,3])
    wrong=1j*(a[1:4,1:4]@b[1:4,1:4]-b[1:4,1:4]@a[1:4,1:4])
    omitted=np.linalg.norm(c[1:4,1:4]-wrong,2)
    omega=np.exp(2j*np.pi/3)
    phase_state=np.array([1,omega,omega**2])/np.sqrt(3)
    phase_cal=np.vdot(phase_state,c[1:4,1:4]@phase_state)
    assert np.isclose(abs(phase_cal),np.sqrt(3)/4)
    beta=.1
    rows=[]
    norms=[]
    for k in (cfg["chiral_magnitude_in_J"],-cfg["chiral_magnitude_in_J"]):
        e,u=np.linalg.eigh(h0+a+b+k*c)
        weights=np.exp(-beta*(e-e.min()))
        rho=(u*(weights/sum(weights)))@u.conj().T
        m=np.trace(rho@c).real
        aa,da=spectral(rho,h0+a,b)
        ab,db=spectral(rho,h0,b)
        # B with A contact, minus B at idle; similarly for the mirrored settings.
        cf=np.r_[aa,-ab]
        df=np.r_[da,db]
        ba,de=spectral(rho,h0+b,a)
        bb,dg=spectral(rho,h0,a)
        cg=np.r_[ba,-bb]
        dg=np.r_[de,dg]
        third=sum(abs(cf.imag)*abs(df)**3)
        signals={}
        for t in (.02,.1,4.):
            f=np.sum(cf*np.exp(1j*df*t)).real
            g=np.sum(cg*np.exp(1j*dg*t)).real
            np.testing.assert_allclose(g,np.sum(cf*np.exp(-1j*df*t)).real,atol=1.e-13)
            delta=f-g
            assert abs(delta/(2*t)-m)<=third*t*t/6+1.e-12
            signals[str(t)]={"four_mean_difference":num(delta),
                             "signed_C_estimate":num(delta/(2*t)),
                             "finite_difference_error_bound":num(third*t*t/6)}
        rows.append({"kappa":k,"mean_C":num(m),"third_spectral_moment_bound":num(third),"by_duration":signals})
        norms.append(num(2*.02*(abs(m)-third*.02**2/6)))
    assert np.isclose(rows[0]["mean_C"],-rows[1]["mean_C"])
    assert rows[0]["by_duration"]["0.1"]["signed_C_estimate"]>0
    return {"round":2336,"beta_in_inverse_J":beta,"full_projected_minus_code_commutator_operator_norm":num(omitted),
            "phase_standard_code_state_mean_chirality":num(phase_cal),
            "thermal_5D_sector":rows,"absolute_short_signal_certified_lower":min(norms),
            "signed_short_statistical_tolerance":.000035,
            "hoeffding_min_trials_per_each_of_four_settings_95_percent":math.ceil(2*np.log(40)/(.000035**2)),
            "new_experimental_measurement":False}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    arg=cli.parse_args()
    raw=(json.dumps(run(),indent=2,allow_nan=False)+"\n").encode()
    out=HERE/"independent_results.json"
    if arg.check:
        if out.read_bytes()!=raw: raise SystemExit("2336 independent mismatch")
    else:
        with out.open("xb") as fp: fp.write(raw)
    print("2336 independent",sha256(raw).hexdigest()[:12])
