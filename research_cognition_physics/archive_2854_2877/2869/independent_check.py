"""Bound the meter's ordered response to the time-averaged and oscillating stresses."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
A=HERE.parent
def old(i,file):
    source, = A.parent.glob(f"archive_*/{i}/{file}")
    return json.loads(source.read_text(encoding="utf8"))

def kernel(j):
    return math.fsum((-1)**i*(math.pi/2)**(2*i)/math.factorial(2*i)/(2*i+j+1) for i in range(16))

def evaluate(live):
    setup=old(2865,"inputs.json")
    m=old(2868,"inputs.json")
    a=setup["initial_spacing_times_mass"]
    lx,ly=old(2857,"inputs.json")["rectangles_in_inverse_higgs_mass"]["narrow"]
    lz=setup["normal_length_in_inverse_mass"]
    vol=lx*ly*lz
    def wave(length):
        N=round(length/a)
        return (2*(1-np.cos(2*math.pi*np.fft.fftfreq(N)))/a**2)
    X,Y,Z=np.ix_(wave(lx),wave(ly),wave(lz))
    w=np.sqrt(1+X+Y+Z)
    Q,P=1/(2*w),w/2
    if live:
        Q=(Q+np.mean(Q))/2
        P=(P+np.mean(P))/2
    U=(Q+P/w**2)/2
    V=(Q-P/w**2)/2
    M=np.maximum(Q,P/w**2)
    def total(x): return 2*float(np.sum(x))/vol  # both actual matter copies
    d=total((X-Y)*U)
    c=total(abs(X-Y)*M)
    cy=total(Y*M)
    cf=total(abs(X-Y)*abs(V)/w)
    h=2.1e-15
    T=m["T_in_inverse_mass"]
    end=T*max(m["relative_window"])
    u=h*end
    kap=old(2865,"results.json")["dimensionless_einstein_coupling"]
    k=2*math.sin(a*math.pi/2)/a
    g=math.pi/(4*T)
    rho_m=(4*k+1+g)/vol
    # At the beginning of parking, only the clock accounts and photon meter carry free energy.
    rho0=64/a**3+rho_m
    rmax=rho0*math.exp(6*u)
    h0=math.sqrt(kap*rho0/3)
    hinc=(3*kap*rmax+3*h*h)*end
    assert 0 < h0-hinc and h0+hinc < h
    anis=kap*rmax*math.exp(3*u)*end**2
    # Include parking, ramp, weight changes, growing anisotropy, and all other source.
    l1=8*c*h*math.exp(12*u)
    constant=(2*rho_m*math.exp(6*u)+2*cy*math.exp(8*u)*anis
              +abs(d)*math.expm1(4*u))
    # Start all meters at zero; after parking and ramp the restored integrated fast
    # component and full phase both differ by at most one unit of field time and a small tail.
    early=3*c+1
    # With a uniform start compare free oscillatory tensors from the end of the ramp.
    # First primitive of J*cos(2*theta) bounded by integration by parts. Weight 1/J<=1.
    bounded_primitive=early+cf*math.exp(4*u)*(1+4*u)/2
    wsum=math.exp(4*u)
    nominal=-k*kap*d*T**3*kernel(2)
    err=k*kap*(constant*T**3*kernel(2)+wsum*l1*T**4*kernel(3)/3+
               bounded_primitive*end**2)
    half=k*kap*((abs(d)+constant)*end**3/6+wsum*l1*end**4/24+
                bounded_primitive*end**2)
    extra=2*half**2*math.exp(2*half)+4*g*.001*T*half
    anti=2*(math.sqrt(12)+math.sqrt(2))*(1+2*g*end)*anis
    delta=err+extra+anti+3e-9
    return {"d_dc":d,"d_t0":total((X-Y)*Q),"sum_B_over_frequency":cf,
            "sum_abs_difference_max_cov":c,"clock_loaded_H0":h0,"expansion_deviation":hinc,
            "linear":nominal,"pressure_error":err,"nonlinear_and_time":extra,
            "squeeze_expectation_error":anti,"interval":[nominal-delta,nominal+delta]}

def calculate():
    on=evaluate(True)
    off=evaluate(False)
    gap=on["interval"][0]-off["interval"][1]-2*old(2868,"inputs.json")["terminal_mean_read_error_per_menu"]
    assert on["d_dc"] < on["d_t0"]/2 < 0 and gap > 0.00015
    return {"read_on":on,"read_off":off,"independent_after_read_allowance_gap":gap}

def same(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(same(v,y[k]) for k,v in x.items())
    if isinstance(x,list):
        return len(x)==len(y) and all(same(a,b) for a,b in zip(x,y))
    return math.isclose(x,y,rel_tol=1e-8,abs_tol=1e-21)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    out=calculate()
    path=HERE/"independent_results.json"
    if args.check:
        assert same(out,json.loads(path.read_text(encoding="utf8")))
    else:
        path.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("2869 independent mean intervention separation:",out["independent_after_read_allowance_gap"])
