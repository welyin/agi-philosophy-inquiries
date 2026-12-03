"""An ionization cycle and an out-of-sample test of the 1992 two-shell ratios."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent


def invert(q, shell, observed):
    """Neutrino mass that matches the published ratio at fixed neutral Q (keV)."""
    w=q-shell
    bare=52.644-q
    return math.sqrt(w*w-(bare*bare/(w*observed))**2)


def evaluate():
    q,dq=2.8632,.0006                    # PENTATRAP neutral-atom Q, keV
    eb,db=65.137,12.493                   # Jung et al. Eq.1, historical binding inputs
    forward,backward=q,eb-db-q
    strip_net=eb-db
    assert math.isclose(strip_net,forward+backward)
    atomic_mass=163*931494.10242           # 163 u in keV, sufficient for estimated recoil
    recoil_ev=1000*backward**2/(2*atomic_mass)
    mass_limit=.019                       # keV, sensitivity comparison only
    data=[(2.047,6855,840),(1.842,4412,485)]
    rows=[]
    for shell,obs,width in data:
        w=q-shell
        r0=backward**2/w**2
        r19=backward**2/(w*math.sqrt(w*w-mass_limit**2))
        # On the physical branch, m(q,R) is increasing in q and R.
        corners=[invert(x,shell,r) for x in (q-dq,q+dq)
                 for r in (obs-width,obs+width)]
        rows.append(dict(historical_line_energy_keV=shell,
                         predicted_for_negligible_mass=r0,predicted_at_19eV=r19,
                         historical_combination=obs,historical_width=width,
                         implied_mass_one_width_eV=[1000*min(corners),1000*max(corners)]))
    assert rows[0]["implied_mass_one_width_eV"][1] < rows[1]["implied_mass_one_width_eV"][0]
    return dict(neutral_EC_budget_keV=forward,bare_Dy_bound_beta_K_budget_keV=backward,
                bare_Dy_continuum_beta_budget_keV=-db-q,
                ideal_electron_rearrangement_cost_keV=strip_net,
                approximate_K_recoil_eV=recoil_ev,independent_rate_test=rows)


def rounded(o):
    if isinstance(o,dict):
        return {k:rounded(x) for k,x in o.items()}
    if isinstance(o,list):
        return [rounded(x) for x in o]
    return round(float(o),7)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    obj=rounded(evaluate())
    data=(json.dumps(obj,indent=2)+"\n").encode()
    path=HERE/"independent_results.json"
    if check:
        if json.loads(path.read_bytes())!=obj:
            raise ValueError("1984 independent check changed")
    else:
        path.write_bytes(data)
    print("1984 independent",hashlib.sha256(data).hexdigest()[:12])
