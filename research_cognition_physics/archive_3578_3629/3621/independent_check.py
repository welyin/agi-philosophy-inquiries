import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

def compute():
    # Frequencies are divided by 2 pi and expressed in MHz. Use time 2 pi*t_us.
    bare = 294.5
    loaded = bare-9.1
    strength = bare**2 - loaded**2
    out = []
    for rate in (36000.,41000.,46000.):
        # Set the in-phase response at the observed real probe frequency.
        dc = strength*(1+(loaded/rate)**2)
        poles = np.roots([1,rate,bare**2,rate*(bare**2-dc)])
        positive = next(z for z in poles if z.imag>0)
        assert np.max(poles.real)<0
        predicted = strength/rate
        width = -2*positive.real
        assert abs(width/predicted-1)<1e-4
        phase = np.angle(rate/(rate-1j*loaded))
        out.append(dict(rate_mhz=rate,electronic_width_mhz=predicted,
                        exact_pole_width_mhz=width,pole_frequency_mhz=positive.imag,
                        charge_lag_rad=phase,relative_dc_to_in_phase=dc/strength-1))
    # Readout loading example only: the same R at zero frequency admits distinct phase delays.
    z0=100e3
    circuit=[]
    for capacitance in (0.,1e-14,1e-12):
        ratio=1/(1-2j*np.pi*loaded*1e6*z0*capacitance)
        circuit.append(dict(shunt_f=capacitance,amplitude_fraction=abs(ratio),
                            phase_rad=np.angle(ratio)))
    return dict(response=out,impedance_examples=circuit)

def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key], saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for x, y in zip(actual, saved):
            compare(x, y)
    else:
        np.testing.assert_allclose(actual, saved, rtol=2e-7, atol=1e-8)


if __name__ == "__main__":
    result = compute()
    output = HERE / "independent_results.json"
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
