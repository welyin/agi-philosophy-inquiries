"""Positive Gaussian time transfer, finite-energy flight envelopes and charge packets."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


ROOT=Path(__file__).resolve().parent
P=json.loads((ROOT/"inputs.json").read_text("utf8"))


def root(f,a,b):
    left=f(a)
    assert left*f(b)<=0
    for _ in range(60):
        mid=(a+b)/2
        if f(mid)*left>0: a=mid
        else: b=mid
    return (a+b)/2


def speed_envelope(m,E):
    c=math.cosh(m)
    s=math.cosh(E)-c
    assert 0<=s<=6
    # Largest sum w_i^2 at fixed sum uses as many saturated axes as possible.
    filled=int(s//2)
    maxsquare=4*filled+(s-2*filled)**2
    return math.sqrt(max(0,2*s-maxsquare))/math.sinh(E),math.sqrt(2*s-s*s/3)/math.sinh(E)


def maxspeed(m):
    c=math.cosh(m)
    d=math.sinh(m)**2
    s=6*d/(d+math.sqrt(d*d+12*d*(c+3)))
    E=math.acosh(s+c)
    return speed_envelope(m,E)[1]


def flight(m,kinetic,ident,direction):
    b=P["bert"]
    scale=m if ident=="rest" else math.sinh(m)
    E=m+scale*kinetic/b["benchmark_mass_energy_MeV"]
    s=math.cosh(E)-math.cosh(m)
    assert s<=2*direction
    v=math.sqrt(2*s-s*s/direction)/math.sinh(E)
    return b["distance_m"]*1e9/(v*b["c_m_s"])


def optics(m,n,temporal_q):
    k=(np.arange(n//2)+.5)*2*np.pi/n
    y,z=k[:,None],k[None,:]
    total=np.zeros(3)
    for x in k:
        c=math.cosh(m)+3-math.cos(x)-np.cos(y)-np.cos(z)
        w=np.sqrt(c*c-1)
        sy2=np.sin(y)**2
        dc=sy2*c/(4*w**5)
        at_q=dc*(2*w*w)/(2*w*w+1-math.cos(temporal_q))
        correlator=sy2*np.exp(-6*np.arccosh(c))/w**2
        total += [np.mean(dc),np.mean(at_q),np.mean(correlator)]
    return (total/len(k)).tolist()


def kernel_spectrum():
    m=P["kernel_test_gap"]
    k=np.array(P["kernel_test_k"])
    E=np.arccosh(np.cosh(m)+np.sum(1-np.cos(k)))
    w=np.sinh(E)
    spacing=0.075
    x=np.arange(-165,166)*spacing
    # Positive Gaussian convolution sandwiched between the two potential factors.
    kernel=np.exp(-((x[:,None]-x[None,:])**2)/2
                  -(np.cosh(E)-1)*(x[:,None]**2+x[None,:]**2)/2)
    evals=np.linalg.eigvalsh(kernel*spacing/np.sqrt(2*np.pi))[::-1]
    measured=np.log(evals[0]/evals[:5])
    assert np.max(abs(measured-np.arange(5)*E))<1e-11
    return dict(E=float(E),single_real_mode_gaps=measured.tolist(),
                vacuum_width_parameter=float(w),rest_transfer_ratio=math.exp(-m))


def packet():
    p=P["packet"]
    m,L=p["gap"],p["L"]
    k=2*np.pi*np.fft.fftfreq(L)
    out={}
    for count in p["directions_active_axes"]:
        center=math.acos(1-(math.cosh(p["total_energy"])-math.cosh(m))/count)
        width=p["momentum_width_physical_lattice"]/math.sqrt(count)
        diff=np.angle(np.exp(1j*(k-center)))
        A=np.exp(-.25*(diff/width)**2-1j*p["source_plane"]*k)
        A/=np.linalg.norm(A)
        E=np.arccosh(np.cosh(m)+count*(1-np.cos(k)))
        w=np.sinh(E)
        distance=round(p["detector_distance"]*math.sqrt(count))
        detector=p["source_plane"]+distance
        def profile(t):
            state=A*np.exp(-1j*E*t)
            b=np.fft.ifft(state*np.sqrt(w))*np.sqrt(L)
            c=np.fft.ifft(state/np.sqrt(w))*np.sqrt(L)
            rho=(b*c.conj()).real
            assert abs(np.sum(rho)-1)<2e-13
            return rho
        def passed(t):
            return np.sum(profile(t)[detector:])-0.5
        t50=root(passed,0.,p["detector_distance"]*3)
        group=math.sqrt(count)*np.sin(k)/w
        v_avg=float(np.sum(abs(A)**2*group))
        first=float(np.sum((np.arange(L)-p["source_plane"])*profile(t50))/math.sqrt(count))
        assert abs(first-t50*v_avg)<1e-9
        out[str(count)]=dict(k_component=center,detector_plane=detector,
                physical_distance=distance/math.sqrt(count),center_velocity=math.sqrt(count)*math.sin(center)/math.sinh(p["total_energy"]),
                average_velocity=v_avg,detected_half_charge_time=t50,
                far_charge_initial=float(passed(0)+.5),charge_centroid_shift=first)
    return out


def run():
    b=P["bert"]
    numerical={}
    for m in P["dimensionless_rest_gaps"]:
        low,hi=[optics(m,n,math.pi/8) for n in P["quadrature_orders"]]
        numerical[str(m)]=dict(kappa=1/(2*(math.cosh(m)+3)),
                rest_slope_squared=m/math.sinh(m),global_vmax=maxspeed(m),
                static_beta=hi[0],euclidean_pi_over_8_beta=hi[1],two_current_correlation_n3=hi[2],
                coarse_grid_delta=np.abs(np.array(hi)-low).tolist())
    target=b["distance_m"]*1e9/(b["c_m_s"]*(b["times_ns"][-1]+b["absolute_timing_ns"]))
    upper=root(lambda m:maxspeed(m)-target,.01,.3)
    examples,calibration={},{}
    for ident in ["inertial","rest"]:
        examples[ident]={}
        calibration[ident]={}
        for m in [b["trial_gap"],b["coarse_gap"]]:
            examples[ident][str(m)]={str(d):[flight(m,T,ident,d) for T in b["nominal_kinetic_MeV"]] for d in (1,3)}
        for d in (1,3):
            mfit=root(lambda m:flight(m,b["nominal_kinetic_MeV"][1],ident,d)-b["times_ns"][1],.03,.2)
            calibration[ident][str(d)]=dict(m_from_middle_central_time=mfit,
                other_two_time_predictions_ns=[flight(mfit,b["nominal_kinetic_MeV"][i],ident,d) for i in (0,2)])
    return dict(exact_transfer=kernel_spectrum(),kernels=numerical,charge_packet=packet(),
                fastest_run_lower_speed_fraction=target,maximum_possible_gap_from_speed_only=upper,
                required_spacing_at_bound_fm={"rest":b["hbar_c_MeV_fm"]*upper/b["benchmark_mass_energy_MeV"],
                      "inertial":b["hbar_c_MeV_fm"]*math.sinh(upper)/b["benchmark_mass_energy_MeV"]},
                trials_flight_ns=examples,central_only_training=calibration)


def close(a,b):
    if isinstance(a,dict): return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list): return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=3e-10,rel_tol=2e-9)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    res=run()
    file=ROOT/"results.json"
    if p.parse_args().check:
        assert close(res,json.loads(file.read_text("utf8"))),"3511 results mismatch"
        print("3511 check passed")
    else:
        file.write_text(json.dumps(res,indent=2)+"\n",encoding="utf8")

