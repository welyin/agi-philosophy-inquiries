"""Real lattice pressure, direct two-qubit propagation, and time-jitter integral enclosures."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent

def read(f): return json.loads((HERE/f).read_text(encoding="utf8"))

def spin_signal(kick, n=8192):
    # Dimensionless t/T. The two Pauli products anticommute, so each time cell has a closed exponential.
    X=np.array([[0,1],[1,0]],complex)
    Y=np.array([[0,-1j],[1j,0]])
    Z=np.diag([1,-1])
    A=np.kron(Y,Y)
    B=np.kron(Z,np.eye(2))
    pointer=np.kron(np.eye(2),X)
    state=np.array([1,0,1,0],complex)/math.sqrt(2)
    for i in range(n):
        t=(i+.5)/n
        h=math.pi/4*A + kick*t*t*B
        e=math.hypot(math.pi/4,kick*t*t)
        state=math.cos(e/n)*state -1j*math.sin(e/n)/e*(h@state)
    value=float(np.vdot(state,pointer@state).real)
    # Integrated operator-norm midpoint variation <= 2 |kick|/(4n), double it for observables.
    return value,abs(kick)/n

def kernels(order,a,b,n=65536):
    u=np.linspace(0,1,n+1)
    phase_lo=math.pi/2*a*(1-u[1:])
    phase_hi=math.pi/2*b*(1-u[:-1])
    lo=np.minimum(np.sin(phase_lo),np.sin(phase_hi))
    hi=np.where((phase_lo<=math.pi/2)&(phase_hi>=math.pi/2),1.,
                np.maximum(np.sin(phase_lo),np.sin(phase_hi)))
    return float(np.mean(u[:-1]**order*lo))-1e-13,float(np.mean(u[1:]**order*hi))+1e-13

def calculate():
    cfg=read("inputs.json")
    prev=read(cfg["prior"])
    geom=read(cfg["geometry"])
    shapes=read(cfg["shapes"])["rectangles_in_inverse_higgs_mass"]
    spacing=geom["initial_spacing_times_mass"]
    dims=[round(L/spacing) for L in shapes["narrow"]+[geom["normal_length_in_inverse_mass"]]]
    axes=np.meshgrid(*(2*(1-np.cos(2*np.pi*np.arange(j)/j))/spacing**2 for j in dims),indexing="ij",sparse=True)
    V=math.prod(dims)*spacing**3
    w=np.sqrt(1+sum(axes))
    d0=math.fsum(((axes[0]-axes[1])/w).ravel())/(2*V)
    ps=float(np.sum((axes[0]+axes[1])/w)/(2*V))
    rho=float(np.sum(w)/(2*V))
    k=math.sqrt(2*(1-math.cos(spacing*math.pi)))/spacing
    T=cfg["T_in_inverse_mass"]
    a,b=cfg["relative_window"]
    K=prev["dimensionless_einstein_coupling"]
    g=math.pi/(4*T)
    r=(4*k+1+g)/V
    # Strictly smaller bootstrap for the whole narrow history.
    h=5.2e-16
    A=h*b*T
    rho_max=(rho+r)*math.exp(6*A)
    assert math.sqrt(K*(rho+r)/3)+(3*K*rho_max+3*h*h)*b*T<h
    amp=-k*K*d0*T**3
    kick=amp/2
    nominal,error=spin_signal(kick)
    reverse,_=spin_signal(-kick)
    square,_=spin_signal(0)
    assert abs(nominal+reverse)<1e-13 and abs(square)<1e-13
    lo2,hi2=kernels(2,a,b)
    _,hi3=kernels(3,a,b)
    # Uniform independent enclosure, integrating over translated final-time coordinates.
    const=2*r*math.exp(10*A) + abs(d0)*math.expm1(4*A)
    slope=10*h*ps*math.exp(14*A)
    max_err=k*K*(const*(b*T)**3*hi2+slope*(b*T)**4*hi3/3)
    L=k*K*((abs(d0)+const)*(b*T)**3/6 + slope*(b*T)**4/24)
    quadratic=math.expm1(2*L)-2*L
    pair=K*rho_max*math.exp(3*A)*(b*T)**2
    squeeze=2*pair
    motion=2*(math.sqrt(12)+math.sqrt(2))/2*squeeze*(1+2*g*b*T)
    guard=max_err+quadratic+motion+1e-12
    low=amp*a**3*lo2-guard
    high=amp*b**3*hi2+guard
    assert low>5.34e-5 and high<2.342e-4 and low<nominal<high
    return {"initial_pressure_difference":d0,"maxwell_wavenumber":k,"kick_at_tau_over_T_one":kick,
            "nominal_full_spin":nominal,"time_slice_error_on_nominal":error,
            "axis_reversed_spin":reverse,"square_spin":square,"volume_time_bound":A,
            "squeeze_bound_on_mean":motion,"nonlinear_dyson_bound":quadratic,
            "finite_time_signal_enclosure":[low,high]}

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    z=calculate()
    if args.check:
        old=read("independent_results.json")
        for k,v in z.items():
            assert np.allclose(v,old[k],rtol=1e-10,atol=1e-15),k
    else:
        (HERE/"independent_results.json").write_text(json.dumps(z,indent=2)+"\n",encoding="utf8")
    print(z["finite_time_signal_enclosure"])
