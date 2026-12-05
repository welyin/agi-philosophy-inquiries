"""Independent rectangle and absolute-density checks, in self-consistent model units."""
import argparse
import hashlib
import json
import math
from pathlib import Path


HERE=Path(__file__).resolve().parent


def lagrangian(phi,x):
    return (1+phi/2)*x+(1+phi)*x*x/4-(2+.6*phi+.2*phi*phi)


def momentum(phi,x):
    return 1+phi/2+(1+phi)*x/2


def gradient(phi,x):
    return x/2+x*x/4-.6-.4*phi


def mix(phi):
    return 1/(6*(1+phi/3))


def speed2(phi,x):
    w=momentum(phi,x)+mix(phi)
    return w/(w+x*(1+phi))


def simpson(function,a,b,n=128):
    h=(b-a)/n
    return h*(function(a)+function(b)
              +4*sum(function(a+i*h) for i in range(1,n,2))
              +2*sum(function(a+i*h) for i in range(2,n,2)))/3


def sound_momentum(phi,x):
    x0=.5
    log_gain=simpson(lambda y:(1/speed2(phi,y)-1)/(2*y),x0,x)
    return (momentum(phi,x0)+mix(phi))*math.exp(log_gain)-mix(phi)


def paths(bias):
    lo,hi=.5,1.5
    low_phi=simpson(lambda x:sound_momentum(0,x),lo,hi)
    high_phi=simpson(lambda x:sound_momentum(1,x),lo,hi)
    def scan(x):
        return simpson(lambda phi:gradient(phi,x)+bias*(x-lo),0,1)
    return low_phi+scan(hi), scan(lo)+high_phi


def run():
    good=paths(0.)
    bad=paths(.12)
    a=lagrangian(0,.5)
    endpoint=a+good[0]
    e_start=2*.5*momentum(0,.5)-a
    e_stop=2*1.5*sound_momentum(1,1.5)-endpoint
    fixed_phi_difference=simpson(lambda x:
        (sound_momentum(1,x)+mix(1))/speed2(1,x)-mix(1),.5,1.5)
    reference=lambda x:2*x*momentum(1,x)-lagrangian(1,x)
    assert abs(fixed_phi_difference-(reference(1.5)-reference(.5)))<1e-9
    assert abs(e_stop-8.425)<1e-9 and abs(good[0]-good[1])<1e-9
    assert abs(bad[0]-bad[1]-.12)<1e-9
    return {"endpoints_phi_X":[[0,.5],[1,1.5]],
            "heldout_pressure_differences":[round(float(t),9) for t in good],
            "pressure_start":round(a,9), "pressure_end":round(endpoint,9),
            "density_start":round(e_start,9), "density_end":round(e_stop,9),
            "fixed_phi_one_density_difference":round(fixed_phi_difference,9),
            "biased_protocol_path_values":[round(float(t),9) for t in bad],
            "closed_integral_with_hidden_force":round(bad[0]-bad[1],9),
            "uniform_sensor_error_rectangle_bound":.04}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    out=(json.dumps(run(),ensure_ascii=False,indent=2)+"\n").encode()
    dest=HERE/"independent_results.json"
    if parser.parse_args().check:
        if dest.read_bytes()!=out:
            raise SystemExit("stored results differ")
    else:
        dest.write_bytes(out)
    print("2561 independent",hashlib.sha256(out).hexdigest()[:12])
