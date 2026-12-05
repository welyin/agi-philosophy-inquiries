"""Reproduce correlated LEP width inputs and independent electron-source weak moments."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf-8-sig"))


def observables(matrix):
    e = np.zeros(len(matrix))
    e[0] = 1
    q = np.trace(matrix@matrix)
    a = e@matrix@e
    v = np.linalg.norm(matrix@e)**2
    return np.array([q,a,v,v/q])


def run():
    cfg = read("inputs.json")
    old = cfg["lepsld_2005"]
    inv,lep = old["widths_MeV_order_invisible_charged_lepton"]
    si,sl = old["errors_MeV"]
    cov = old["correlation"]*si*sl
    ratio = inv/lep
    sig = math.sqrt((si/lep)**2+(inv*sl/lep**2)**2-2*inv*cov/lep**3)
    r,sr = old["published_ratio_and_error"]
    theory,st = old["SM_ratio_and_error"]
    assert abs(ratio-r)<.002 and abs(sig-sr)<.001
    n,err = r/theory,math.hypot(sr/theory,r*st/theory**2)
    n0,s0 = old["published_N_and_error"]
    assert abs(n-n0)<.001 and abs(err-s0)<.0002
    c3 = np.eye(3)
    c4 = np.diag([1.,1.,.5,.5])
    c4[0,3]=c4[3,0]=.5
    assert np.linalg.eigvalsh(c4)[0]>0
    obs = [observables(c) for c in (c3,c4)]
    assert np.allclose(obs[0][:2],obs[1][:2])
    assert np.isclose(obs[1][-1]-obs[0][-1],1/12)
    for z,w in ((1+.3j,.4j),(-.7j,2-1.1j),(0,1),(1,0)):
        values = []
        for c in (c3,c4):
            electron=np.zeros_like(c)
            electron[0,0]=1
            values.append(np.linalg.norm(z*c+w*electron)**2)
        assert np.isclose(values[0],values[1])
    # Both bounds on the one-leg overlap for any positive C with Q=3, A=1.
    q,a=obs[0][:2]
    overlap=np.sqrt(a/np.sqrt(q))
    root=np.array([overlap,np.sqrt(1-overlap**2)])
    extremal=np.sqrt(q)*np.outer(root,root)
    assert np.allclose(observables(extremal)[[0,1,3]],[q,a,a/np.sqrt(q)])
    lsnd=cfg["LSND"]
    alln,*bk=lsnd["events_beam_excess_C_numu_antinu_mu"]
    assert alln-sum(bk)==191
    observed,sstat,ssys=lsnd["coefficient_units_1e_minus45_cm2_per_MeV"]
    error=math.hypot(sstat,ssys)
    predictions=[lsnd["SM_coefficient"]+lsnd["sigma0_coefficient"]*lsnd["pure_NC_in_sigma0"]*(o[2]-1) for o in obs]
    offset=predictions[1]-predictions[0]
    lope=lsnd["sigma0_coefficient"]*lsnd["pure_NC_in_sigma0"]
    jn,js=cfg["janot_jadach"]["N_and_error"]
    hi=cfg["L3"]["high_only"]
    return {"old_from_rounded_table_ratio_sigma":[round(ratio,6),round(sig,6)],
            "old_from_eq_7_7_N_sigma":[round(n,6),round(err,6)],
            "updated_line_shape_2error_window":[round(jn-2*js,6),round(jn+2*js,6)],
            "L3_high_energy_template_error_quadrature":round(math.sqrt(sum(v*v for v in hi[1:])),8),
            "light_matrices_Q_A_V_X":[list(map(lambda v:round(float(v),9),o)) for o in obs],
            "PSD_exchange_extrema_at_Q3_A1":[round(a*a/q,9),round(a/np.sqrt(q),9)],
            "LSND_selected_electron_neutrino_events":alln-sum(bk),
            "LSND_conditioned_coefficient_predictions":[round(v,7) for v in predictions],
            "LSND_conditional_coefficient_uncertainty":round(error,7),
            "LSND_coefficient_model_separation_in_reported_errors":round(offset/error,7),
            "LSND_conditional_X_error_at_Q3_A1":round(error/(q*lope),7),
            "new_pair_exchange_gap":round(obs[1][-1]-obs[0][-1],9)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result=run()
    wire=json.dumps(result,indent=2)+"\n"
    if parser.parse_args().check:
        assert result==read("results.json")
    else:
        (HERE/"results.json").write_text(wire,encoding="utf-8")
    print("1913 main",hashlib.sha256(wire.encode()).hexdigest()[:12])
