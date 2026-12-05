"""Dark-to-bright finite transfer and a common, independently marked optical coordinate."""
import argparse
import hashlib
import json
from math import ceil, factorial, log, pi, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def close(a, b):
    np.testing.assert_allclose(a, b, atol=2e-11, rtol=1e-11)


def ring(weights):
    n = len(weights)
    matrix = np.zeros((n, n), dtype=complex)
    for site, weight in enumerate(weights):
        target = (site+1)%n
        matrix[target,site] = -weight
        matrix[site,target] = -weight.conjugate()
    return matrix


def spectrum(matrix, source, receiver):
    energies, vectors = np.linalg.eigh(matrix)
    coefficients = (receiver.conj()@vectors)*(vectors.conj().T@source)
    return lambda times: np.exp(-1j*np.outer(np.atleast_1d(times),energies))@coefficients


def j1_over_x(x):
    term = np.full_like(x, .5)
    result = term.copy()
    for j in range(32):
        term *= -x*x/(4*(j+1)*(j+2))
        result += term
    return result


def transfer_from_dark(samples, end, mass):
    # Only the frozen dark data enter here. Linear interpolation makes the data requirement finite.
    grid = np.linspace(0, end, len(samples))
    nodes, weights = np.polynomial.legendre.leggauss(16)
    step = grid[1]-grid[0]
    times = (grid[:-1,None] + .5*step*(nodes+1)).reshape(-1)
    values = np.interp(times,grid,samples.real) + 1j*np.interp(times,grid,samples.imag)
    kernel = mass**2*times*j1_over_x(mass*np.sqrt(end*end-times*times))
    integral = .5*step*np.sum((kernel*values).reshape(-1,len(nodes))@weights)
    return np.exp(1j*mass*end)*(samples[-1]-integral)


def number(value):
    return round(float(value), 10)+0.


def finite_device(cfg):
    weights=np.array(cfg["nearest_ring_hop_units"], dtype=float)
    n=len(weights)
    even=np.diag((np.arange(n)%2==0).astype(float))
    gamma=2*even-np.eye(n)
    hop=ring(weights)
    mass=cfg["onsite_bond_gap"]/2
    bright=hop-2*mass*even
    centered=bright+mass*np.eye(n)
    close(centered@centered, hop@hop+mass*mass*np.eye(n))
    source=np.eye(n)[cfg["even_source"]]
    receiver=np.eye(n)[cfg["odd_receiver"]]
    end=cfg["time_hbar_per_hop_unit"]
    count=cfg["dark_trace_intervals"]
    times=np.linspace(0,end,count+1)
    dark_data=spectrum(hop,source,receiver)(times)
    predicted=transfer_from_dark(dark_data,end,mass)
    exact=spectrum(bright,source,receiver)(end)[0]
    # An independent full functional-calculus integral, without linear interpolation, validates the kernel.
    x,w=np.polynomial.legendre.leggauss(36)
    s=(x+1)*end/2
    continuous=dark_data[-1]-end/2*np.dot(w,mass**2*s*j1_over_x(mass*np.sqrt(end**2-s**2))
                                            *spectrum(hop,source,receiver)(s))
    close(continuous*np.exp(1j*mass*end),exact)
    norm_bound=np.max(np.sum(abs(hop),axis=1))
    interpolation=norm_bound**2*(end/count)**2/8
    point_error=cfg["maximum_complex_amplitude_error_at_each_sample"]
    z=(mass*end)**2/4
    # A 16-node Gauss rule is exact through degree 31. The first omitted
    # Bessel term after multiplication by the interpolant has index 15.
    first_tail=z**15/(factorial(15)*factorial(16))
    quadrature_error=(1+point_error)*4*z*first_tail/(1-z/(16*17))
    assert quadrature_error<1e-9
    allowance=(1+z)*(interpolation+point_error)+1e-9
    assert abs(predicted-exact)<allowance
    errorweights=weights.copy()
    errorweights[cfg["challenged_bright_only_minus_edge_start"]] *= -1
    alternative=ring(errorweights)-2*mass*even
    reflection=np.eye(n)[:,(-np.arange(n))%n]
    reflection[:,cfg["odd_receiver"]]*=-1
    close(reflection@alternative,alternative@reflection)
    close(spectrum(alternative,source,receiver)(times),np.zeros_like(times))
    # Check the two channels together in their common nine-state material and in the full graph.
    u=np.eye(3).reshape(-1)/sqrt(3)
    d=np.roll(np.eye(3),1,axis=0).reshape(-1)/sqrt(3)
    p=np.outer(u,u.conj())
    close(np.vdot(u,d),0.)
    both=np.kron(hop,np.eye(9))-2*mass*np.kron(even,p)
    for material,expected in [(u,exact),(d,dark_data[-1])]:
        close(spectrum(both,np.kron(source,material),np.kron(receiver,material))(end)[0],expected)
    alternating=np.diag((-1.)**np.arange(n))
    close(gamma,alternating)
    total_samples=ceil(4*log(4*(count+1)/.05)/point_error**2)
    transmission=[max(0.,abs(predicted)-allowance)**2,min(1.,abs(predicted)+allowance)**2]
    return {"named_dark_trace_real_imag": [[number(z.real),number(z.imag)] for z in dark_data],
            "predicted_bright_amplitude_real_imag": [number(predicted.real),number(predicted.imag)],
            "direct_bright_amplitude_real_imag": [number(exact.real),number(exact.imag)],
            "direct_bright_arrival":number(abs(exact)**2),"bright_selective_pi_link_arrival":0,
            "max_error_bright_amplitude":number(allowance),"allowed_bright_arrival":list(map(number,transmission)),
            "ideal_source_and_receiver_eligible_per_ready_root_before_route_loss":.375,
            "sufficient_independent_samples_per_time_per_quadrature_at_family_95_percent":total_samples}


def smooth_device(cfg):
    eta=cfg["speed_profile_epsilon"]
    length=cfg["ring_circumference_in_length_units"]
    k=cfg["optical_wave_number"]
    mass=cfg["half_gap_in_hbar_per_time"]
    end=pi/(2*sqrt(k*k+mass*mass))
    p=mass**2/(k*k+mass*mass)
    output=[]
    for n in cfg["sites"]:
        assert n%4==0
        a=length/n
        x=np.arange(n)*a
        v=1/(1+eta*np.cos(x))
        y=x+eta*np.sin(x)
        weights=np.sqrt(v*np.roll(v,-1))/(2*a)
        h=ring(weights)
        selected=np.diag((np.arange(n)%2==0).astype(float))
        r=(1j**np.arange(n))*np.exp(1j*k*y)/np.sqrt(n*v)
        l=((-1j)**np.arange(n))*np.exp(1j*k*y)/np.sqrt(n*v)
        close(np.array([np.vdot(r,r),np.vdot(l,l),np.vdot(l,r)]),[1,1,0])
        heavy=abs(spectrum(h-2*mass*selected,r,l)(end)[0])**2
        light=abs(spectrum(h,r,l)(end)[0])**2
        third=k**3*(1+eta)**3+3*k**2*(1+eta)*eta+k*eta
        error=sqrt(2/(1-eta))*end*a*a*third/6
        assert abs(heavy-p)<=2*error and light<=error**2
        output.append({"sites":n,"bright_opposite_carrier_probability":number(heavy),
                       "dark_opposite_carrier_probability":number(light),
                       "continuum_bright_probability":number(p),"upper_state_norm_error":number(error)})
    return output


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    result={"finite":finite_device(cfg),"nonuniform_ring":smooth_device(cfg["smooth_example"])}
    raw=(json.dumps(result,indent=2)+"\n").encode("utf-8")
    out=HERE/"results.json"
    if args.check:
        if out.read_bytes()!=raw:
            raise SystemExit("finite material transfer or continuum comparison differs")
    else:
        out.write_bytes(raw)
    print("2086 dark trace and massive transfer",hashlib.sha256(raw).hexdigest()[:12])
