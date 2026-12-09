"""A positive-time three-mode clock, an oscillator rival and its energy/visibility bounds."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def read(f):
    return json.loads((HERE/f).read_text(encoding="utf8"))


def pair_phase(i,j,k,alpha):
    # Chronological order. A signed half swap on ik conjugates the positive
    # jk edge projector to the negative ij projector; the two ij pieces commute.
    return [(i,j,alpha/2),(i,k,math.pi/2),(j,k,alpha/2),(i,k,math.pi/2)]


def transform(seq,error=0.):
    eye=np.eye(3,dtype=complex)
    out=eye
    for i,j,angle in seq:
        v=eye[:,i]+eye[:,j]
        step=eye+(np.exp(-2j*angle*(1+error))-1)*np.outer(v,v.conjugate())/2
        out=step@out
    return out


def calculate():
    cfg=read("inputs.json")
    pulse=read(cfg["controls"])
    rate=pulse["link_frequency_Hz"]
    life=read(cfg["lifetime"])["common_population_lifetime_s"]
    zeta=np.exp(2j*np.pi/3)
    x=[(1,2,np.pi/2),(0,1,np.pi/2)]
    z=pair_phase(0,1,2,4*np.pi/3)+pair_phase(0,2,1,2*np.pi/3)
    inv=lambda seq:[(i,j,np.pi-a) for i,j,a in reversed(seq)]
    words={"X3":x*3,"Z3":z*3,"commutator":inv(x)+inv(z)+x+z}
    X,Z=transform(x),transform(z)
    assert np.allclose(Z,np.diag([1,zeta,zeta**2]))
    assert np.allclose(Z@X,zeta*X@Z)
    outputs={}
    for name,seq in words.items():
        target=zeta if name=="commutator" else 1.
        assert np.allclose(transform(seq),np.eye(3)*target)
        angles=sum(a for _,_,a in seq)
        seconds=angles/(2*np.pi*rate)
        survival=np.exp(-seconds/life)
        loose=transform(seq,pulse["allowed_relative_pulse_area_error"])
        delta=2*angles*cfg["new_certified_relative_pulse_area"]
        instrumental=cfg["combined_complex_fringe_halfwidth"]
        # Matched loss arms with no phase/information leakage in the surviving sector.
        lower=survival*(1-delta**2/2)-instrumental
        angle_err=math.asin(delta+instrumental/survival)
        assert lower>cfg["return_floor"]
        if name=="commutator":
            assert angle_err<cfg["commutator_phase_tolerance_rad"]
        outputs[name]=dict(pulses=len(seq),us=round(seconds*1e6,8),survival=round(float(survival),8),
                           guaranteed_all_start_modulus=round(float(lower),8),
                           phase_error_upper_rad=round(angle_err,8),
                           uniform_native_positive_area_error_phase_bias_rad=round(float(np.angle(np.trace(loose)/(3*target))),8))
    v=cfg["return_floor"]
    theta=2*np.pi/3
    min_area=theta-cfg["commutator_phase_tolerance_rad"]
    # Symmetric Gaussian pair maximizes weaker cube coherence. The nonGaussian
    # inequality here is for two conjugate directions on one calibrated mode.
    gaussian_limit=np.exp(-9*min_area/4)
    single_mode_n=9*min_area*v**2/(4*(1-v*v))-.5
    freq=read(cfg["clock_modes"])["target_frequency_Hz"]
    g=cfg["finite_grid"]; M=g["groups"]; b=g["one_bump_halfwidth"]
    ell=math.sqrt(theta)
    assert 2*b<ell and M%2==1
    wave=3*ell
    # Density over [-b,b] is (1+cos(pi*x/b))/(2b).
    sinc=lambda t:np.sinc(t/np.pi)
    bump=float(sinc(wave*b)+(sinc(wave*b-np.pi)+sinc(wave*b+np.pi))/2)
    n=((3*ell)**2*(M*M-1)/12+(2/3)*ell**2+
       b*b*(1/3-2/np.pi**2)+(np.pi/(2*b))**2-1)/2
    shift=(M-1)/M
    assert min(bump,shift)>=v
    # Check the finite continuum counterexample by direct compact-support integration.
    nodes,wt=np.polynomial.legendre.leggauss(64)
    def packet(t,l):
        ans=0.
        for j in range(-(M//2),M//2+1):
            dx=t-(3*j+l)*ell
            ans+=np.where(abs(dx)<b,np.cos(np.pi*dx/(2*b))/np.sqrt(M*b),0.)
        return ans
    vals=np.zeros(4,complex)
    for l in [-1,0,1]:
        for j in range(-(M//2),M//2+1):
            t=(l+j*3)*ell+b*nodes
            state=packet(t,l)
            vals+=np.array([wt@(b*state**2*np.exp(1j*ell*t)),wt@(b*state*packet(t-ell,l)),
                            wt@(b*state**2*np.exp(3j*ell*t)),wt@(b*state*packet(t-3*ell,l))])/3
    np.testing.assert_allclose(vals,[0,0,bump,shift],atol=1e-11)
    return dict(compiled=outputs,gaussian_upper_on_weaker_cube=round(float(gaussian_limit),8),
                arbitrary_state_single_canonical_mode_excess_quanta_lower=round(single_mode_n,7),
                corresponding_energy_over_h_GHz=round(single_mode_n*freq/1e9,7),
                nonGaussian_finite_mixed_packet=dict(single_open_fringes=[0,0],cube_fringes=[round(bump,8),shift],
                     quanta=round(n,7),energy_over_h_GHz=round(n*freq/1e9,7)),
                scope="three global modes, stable identical operations across words; bounds on stated alternative realizations, not a color field derivation")


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--check",action="store_true")
    result=calculate()
    path=HERE/"results.json"
    if a.parse_args().check:
        assert result==read("results.json")
    else:
        with path.open("x",encoding="utf8",newline="\n") as out:
            out.write(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))
