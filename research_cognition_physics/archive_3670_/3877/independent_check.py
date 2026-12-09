"""Independently propagated force/sensor noise, in-loop current and feedback work."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent

def run(inputs):
    omega=2*math.pi*inputs["test_frequency_Hz"]
    scale=inputs["effective_mass_kg"]*omega**2
    inverse_free=-scale
    imp=inputs["extra_imprecision_ASD_m_per_sqrt_Hz"]
    rho=inputs["classical_correlation_fraction"]
    rows=[]
    for q in inputs["dimensionless_damping_cases"]:
        ctrl=scale*(1+1j*q)
        eff=1/(inverse_free+ctrl)
        # Columns are a normalized technical force and an independent readout unit.
        y=eff*np.array([scale,inverse_free])
        x=eff*np.array([scale,-ctrl])
        assert np.allclose(y-x,[0,1])
        pairs=[]
        for sign in [1,-1]:
            corr=sign*1j*rho*inverse_free/scale
            covariance=np.array([[1,corr],[corr.conjugate(),1]])
            assert np.min(np.linalg.eigvalsh(covariance))>0
            power=lambda a,b: a@covariance@b.conj()
            y_relative=float(power(y,y).real)
            x_relative=float(power(x,x).real)
            assert math.isclose(y_relative,2/q**2)
            assert math.isclose(x_relative,1+2/q**2+sign*2*rho/q)
            watt_density=float(power(-ctrl*y,1j*omega*x).real)*imp**2
            pairs.append({"sign":sign,"inloop_PSD_in_extra_units":y_relative,
                          "physical_PSD_in_extra_units":x_relative,
                          "feedback_power_cross_spectrum_W_per_Hz":watt_density})
        delta_watt=pairs[0]["feedback_power_cross_spectrum_W_per_Hz"]-pairs[1]["feedback_power_cross_spectrum_W_per_Hz"]
        assert math.isclose(delta_watt,-2*rho*omega*scale*imp**2,rel_tol=1e-12)
        rows.append({"damping_ratio":q,"pairs":pairs,"feedback_power_difference_W_per_Hz":delta_watt})
    return {"force_ASD_N_per_sqrt_Hz":scale*imp,"extra_sensor_PSD_fraction_of_measured_order":
            (imp/inputs["measured_imprecision_ASD_order_m_per_sqrt_Hz"])**2,"design_rows":rows}

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run(json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8")))
    path=HERE/"independent_results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf8"))==result
        print("3877: equal in-loop spectra with unequal motion and feedback work checked")
    else:
        with path.open("x",encoding="utf8") as f:
            f.write(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
