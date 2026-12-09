"""Relative harmonic phase, a passive all-pass counterexample, and timing freedom."""
import argparse
import cmath
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent

def invariant(second, third):
    return (second / abs(second))**3 * (third.conjugate() / abs(third))**2

def check_return_loss(hypothetical_gain):
    # Two isometries differ only in the unobserved physical destination of lost photons.
    import numpy as np
    t=1/hypothetical_gain
    dimension=3
    def reduced(receiver_lost_at_heat):
        psi=np.zeros((2,dimension,dimension,dimension),complex)
        incoming=np.array([[1,1j,0],[0,1,-1j]],dtype=complex)/2
        for partner in range(2):
            for n in range(dimension):
                for lost in range(n+1):
                    weight=math.sqrt(math.comb(n,lost)*t**(n-lost)*(1-t)**lost)
                    a,b=(lost,0) if receiver_lost_at_heat else (0,lost)
                    psi[partner,n-lost,a,b]+=incoming[partner,n]*weight
        assert np.isclose(np.linalg.norm(psi),1)
        joint=psi.reshape(2*dimension,-1)
        return joint@joint.conj().T
    assert np.allclose(reduced(True),reduced(False),atol=1e-14,rtol=0)
    return {"hypothetical_old_fraction":t,"energy_off_receiver_mJ_per_J":1000*(1-t)}

def compute(cfg):
    rows = []
    for f in cfg["freq_rotor_Hz"]:
        def response(harmonic):
            u = harmonic*f/cfg["filter_pole_Hz"]
            return (1-1j*u)/(1+1j*u)
        gains = [response(n) for n in cfg["harmonics"]]
        angle = cmath.phase(invariant(*gains))
        def transform(n, value):
            offset = 0.37 + 2*math.pi*f*cfg["illustrative_relative_delay_s"]
            return value * cmath.exp(1j*n*offset)
        shifted = [transform(n,z) for n,z in zip(cfg["harmonics"],gains)]
        assert abs(invariant(*shifted)-invariant(*gains)) < 2e-14
        assert max(abs(abs(z)-1) for z in gains) < 1e-14
        assert abs(invariant(transform(2,1),transform(3,1))-1) < 2e-14
        error = sum(cfg["harmonics"])*cfg["single_harmonic_phase_precision_rad"]
        rows.append({"spin_Hz":f,"allpass_closure_rad":angle,
                     "interval_halfwidth_rad":error,"intervals_disjoint_from_flat":abs(angle)>2*error,
                     "phase_delay_3f_degrees_for_1ms":360*3*f*cfg["illustrative_relative_delay_s"]})
    return {"return_loss":check_return_loss(cfg["hypothetical_return_gain"]), "proposed_phase_test":rows,"published_absolute_phase_for_hanford":False}

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    inp=json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8"))
    result=compute(inp)
    dest=HERE/"independent_results.json"
    if args.check:
        assert json.loads(dest.read_text(encoding="utf8"))==result
        print("3874 independent phase closure, equal magnitudes and delay freedom verified")
    else:
        with dest.open("x",encoding="utf8") as f:
            f.write(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
