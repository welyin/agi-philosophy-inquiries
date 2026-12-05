"""Uniform clock herald and the common pre-read FLRW source of the dressed detector."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent

def run():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    old=json.loads((HERE/cfg["thermal"]).read_text(encoding="utf8"))
    gr=json.loads((HERE/cfg["gravity"]).read_text(encoding="utf8"))
    p=[r["flag"] for r in old["cases"]]
    m=cfg["mass"]; w=cfg["width"]; speed=cfg["internal_speed"]
    lo,hi=cfg["eta"]
    disp=math.pi/(math.sqrt(3)*w)
    margin=cfg["initial_center"]+speed*lo-cfg["on_at"]
    assert cfg["initial_center"]+w<0 and margin>0
    prob=1-((w+hi*disp/m)/margin)**2
    clock_energy=(m*speed**2+disp**2/m)/2
    radiation=4561/78+clock_energy
    dust=cfg["common_rest_energy_old"]
    kappa=gr["calibrated_kappa_in_field_units"]
    slope=math.sqrt(kappa*(radiation+dust)/3)
    b=kappa*dust/12
    # Keep small components independently visible beside the huge carrier energy.
    from decimal import Decimal, localcontext
    with localcontext() as ctx:
        ctx.prec=45
        D=Decimal
        pi=D("3.1415926535897932384626433832795028841971694")
        spread=pi*pi/(6*D(str(w))**2*D(str(m)))
        split=D(4561)/D(78)+spread+D(str(dust))
        carrier=D(str(m))*D(str(speed))**2/2
        assert abs((carrier+split)-carrier-split)<D("1e-28")
        assert D("0.0164")<spread<D("0.0165")
    axes=[]
    for eta in cfg["eta"]:
        a=1+slope*eta+b*eta**2
        assert abs((slope+2*b*eta)**2-kappa*(radiation+dust*a)/3)<2e-4
        proper=(eta+slope*eta**2/2+b*eta**3/3)/gr["c0"]
        axes.append([a,proper])
    return {"clock_energy_old":clock_energy, "clock_spread_energy_old":float(spread),
            "all_initial_energy_in_excess_of_clock_carrier":float(split),"herald_probability_lower":prob,
            "unconditional_joint_gaps_lower":[prob*(1-2*x)*cfg["conditional_field_probability_gap"] for x in p],
            "scale_and_proper_clock_at_endpoints":axes,"dressed_versus_bare_field_energy_on_herald":.125}

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    out=HERE/"results.json";d=run()
    if parser.parse_args().write:out.write_text(json.dumps(d,indent=2)+"\n",encoding="utf8")
    else:
        old=json.loads(out.read_text(encoding="utf8"))
        for k,v in d.items():np.testing.assert_allclose(v,old[k],rtol=1e-12,atol=1e-25)
    print("2807: autonomous internal clock, physical mixed receiver and shared pre-read energy")
