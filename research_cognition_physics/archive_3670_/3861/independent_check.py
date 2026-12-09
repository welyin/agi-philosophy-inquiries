"""Signed Bragg photon flow versus two-branch material excitation in a finite pulse."""
import argparse, json, math
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
def run():
    p=json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8"))
    f=p["same_87Rb_reported"]["frequency_Hz"]
    pulse_rows=[]
    for ms in p["design"]["pulse_ms"]:
        t=ms/1000
        R=np.sinc(2*f*t)**2
        # Directly integrate the counter-rotating amplitude, independent of sinc evaluation.
        nodes,weights=np.polynomial.legendre.leggauss(32)
        amp=.5*np.dot(weights,np.exp(2j*np.pi*f*t*(nodes+1)))
        assert abs(abs(amp)**2-R)<1e-13
        pulse_rows.append([ms,*[round(float(x),9) for x in (R,1-R,1+R,2*R/(1+R))]])
    # Energy in two initial coherent modes with known phase: choose the squeezer
    # phase in quadrature to their anomalous product, so its interference term is zero.
    initial_total=pulse_rows[2][3]
    r=p["design"]["squeeze_r"]
    extra=2*(initial_total+1)*math.sinh(r)**2
    tol=p["design"]["carrier_energy_error_fraction"]
    limit=tol/(2-tol)
    safe_ms=1e3/(2*math.pi*f*math.sqrt(limit))
    return {"rows_ms_backward_relative_signed_net_total_and_missing_fraction":pulse_rows,
            "pointwise_reverse_over_forward_needed_for_5pct_energy_accuracy":round(limit,10),
            "sufficient_all_later_square_pulse_duration_ms":round(safe_ms,8),
            "secondary_squeeze_example_0p5ms":{
                "initial_net_each_candidate":pulse_rows[2][2],
                "initial_total":initial_total,
                "additional_quanta_second_candidate":round(extra,9),
                "additional_matter_energy_J_per_ensemble_unit":float(format(extra*p["h_Js"]*f,".10g"))}}
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--check",action="store_true");opt=ap.parse_args()
    output=HERE/"independent_results.json";result=run()
    if opt.check:
        assert result==json.loads(output.read_text(encoding="utf8"));print("3861 signed photon and energy checks match")
    else:
        output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
