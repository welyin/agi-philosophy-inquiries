"""Causal counterpropagating pulse on an independently fixed null scalar background."""
import argparse
import hashlib
import json
import math
from pathlib import Path

RESULT = Path(__file__).with_name("independent_results.json")


def calculate():
    lam=.01
    def phidot(t):
        return 3*math.pi*(math.sin(math.pi*t)**2)*math.cos(math.pi*t)
    n=512
    intensity=sum(phidot((i+.5)/n)**2 for i in range(n))/n
    exact=9*math.pi**2/16
    assert abs(exact-intensity)<3e-14
    for t in (0.,.1,.31,.52,.85,1.):
        a=phidot(t)
        # Characteristic covector of v-lambda*int a^2 du=const:
        ku,kv=-lam*a*a,1.
        assert abs(-2*ku*kv-2*lam*a*a*kv*kv)<1e-15
        assert -2*(lam*a*a) <= 0
    def coefficients(phi, scale):
        f=scale*(1+phi**2)
        fp=2*scale*phi
        fpp=2*scale
        z=scale*(1+phi**4)
        return (z+fpp)/f, fp/f, z/f
    for phi in (-1.2,-.2,0.,1.3):
        a=coefficients(phi,1)
        b=coefficients(phi,7.3)
        assert max(abs(x-y) for x,y in zip(a,b))<5e-16
    return {"profile":"phi/A = sin(pi*u/L)^3 on [0,L]",
            "integrated_gradient_squared_in_units_A2_over_L":round(exact,12),
            "lambda_in_units_L2_over_A2":lam,
            "null_time_shift_delta_v_over_L":round(lam*intensity,11),
            "static_receiver_time_shift_in_units_L":round(math.sqrt(2)*lam*intensity,11),
            "unchanged_forward_characteristic_shift":0,
            "peak_lambda_gradient_squared":round(lam*4*math.pi**2/3,11),
            "bound_lambda_A2_over_L2_if_delay_uncertainty_0.005L":round(.005/exact,11)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=json.dumps(calculate(),indent=2,sort_keys=True,ensure_ascii=False)+"\n"
    if args.check:
        if RESULT.read_text(encoding="utf-8")!=data:
            raise SystemExit("stored results differ")
    else:
        RESULT.write_bytes(data.encode("utf-8"))
    print(hashlib.sha256(data.encode("utf-8")).hexdigest()[:12])
