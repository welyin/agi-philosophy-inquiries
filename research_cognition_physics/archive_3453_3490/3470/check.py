"""Phase-quadrature torque, static texture and signed atom counts in a binary superfluid."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def channels(cfg, length, omega):
    eps = 4*cfg["J"]*np.sin(np.pi/length)**2
    density = cfg["n"]*(cfg["U"]+cfg["U12"])
    spin = cfg["n"]*(cfg["U"]-cfg["U12"])
    a, b = eps+omega, eps+omega+spin
    ws, wd = np.sqrt(a*b), np.sqrt(eps*(eps+density))
    return dict(length=length, reference=omega, epsilon=eps, omega_density=wd, omega_spin=ws,
                chi_density=1/(eps+density), chi_imbalance=1/b, chi_phase=1/a,
                first_moment_D=eps, first_moment_Z=a, first_moment_Y=b,
                quarter_time=np.pi/(2*ws), S_D=eps/wd, S_Z=a/ws, S_Y=b/ws)


def fourier_cos(values, pattern):
    return float(2*np.mean(values*pattern))


def stationary(cfg, length, omega):
    # At zero current a planar pseudospin and equal populations extremize the stationary energy.
    # Vary the total density and phase at every site. Hold the mean density and orientation fixed.
    J, h = cfg["J"], cfg["phase_drive"]
    eps = 4*J*np.sin(np.pi*np.fft.fftfreq(length))**2
    dens = cfg["n"]*(cfg["U"]+cfg["U12"])
    pattern = np.cos(2*np.pi*np.arange(length)/length)
    x = np.ones(length)
    phi = np.zeros(length)
    phase_inverse = np.zeros(length)
    phase_inverse[1:] = 2/(eps[1:]+omega)
    for _ in range(28):
        radial = dens*(x-1)/2-(omega*np.cos(phi)+h*pattern*np.sin(phi))/2
        angle = x*(omega*np.sin(phi)-h*pattern*np.cos(phi))/2
        for step in (-1,1):
            neighbor = np.roll(x,step)
            diff = (phi-np.roll(phi,step))/2
            radial += J*(1-np.sqrt(neighbor/x)*np.cos(diff))
            angle += J*np.sqrt(x*neighbor)*np.sin(diff)
        radial -= np.mean(radial)
        phi -= .8*np.fft.ifft(np.fft.fft(angle)*phase_inverse).real
        x -= .8*np.fft.ifft(np.fft.fft(radial)*2/(dens+eps)).real
    assert max(np.max(abs(angle)), np.max(abs(radial)))<1e-12
    y = x*np.sin(phi)
    return dict(relative_phase_mode=fourier_cos(phi,pattern), population_Y_over_n=fourier_cos(y,pattern),
                total_density_second_harmonic=fourier_cos(x-1,2*pattern**2-1),
                maximum_static_spin_imbalance=0.0)


def propagate(cfg, length, omega, dt_max):
    n, j, h = cfg["n"], cfg["J"], cfg["phase_drive"]
    k = 2*np.pi*np.fft.fftfreq(length)
    pattern = np.cos(2*np.pi*np.arange(length)/length)
    hy = h*pattern
    rows = channels(cfg,length,omega)
    quarter = rows["quarter_time"]
    steps = math.ceil(quarter/dt_max)
    dt = quarter/steps
    kinetic = np.exp(-1j*dt*2*j*np.sin(k/2)**2)
    field = np.hypot(omega,hy)
    sinc = (dt/2)*np.sinc((dt/2)*field/np.pi)
    co = np.cos(dt*field/2)
    psi = np.full((2,length),np.sqrt(n/2),dtype=complex)
    def interaction_half():
        occ = abs(psi)**2
        pot = cfg["U"]*occ + cfg["U12"]*occ[::-1]
        psi[:] *= np.exp(-.5j*dt*pot)
    out = []
    for i in range(2*steps):
        psi = np.fft.ifft(np.fft.fft(psi,axis=1)*kinetic,axis=1)
        interaction_half()
        v0,v1 = psi
        psi = np.stack((co*v0+(1j*omega+hy)*sinc*v1, co*v1+(1j*omega-hy)*sinc*v0))
        interaction_half()
        psi = np.fft.ifft(np.fft.fft(psi,axis=1)*kinetic,axis=1)
        if i+1 in (steps,2*steps):
            rho = abs(psi)**2
            total = np.sum(rho,axis=0)
            assert abs(np.mean(total)/n-1)<4e-11
            z = fourier_cos((rho[0]-rho[1])/n,pattern)
            y = fourier_cos(2*np.imag(psi[0].conj()*psi[1])/n,pattern)
            energy = np.mean(j*np.sum(abs(psi-np.roll(psi,1,axis=1))**2,axis=0)
                             +cfg["U"]*np.sum(rho*rho,axis=0)/2+cfg["U12"]*rho[0]*rho[1]
                             -omega*np.real(psi[0].conj()*psi[1]))
            flat = (cfg["U"]+cfg["U12"])*n*n/4-omega*n/2
            work = energy-flat
            assert abs(work-h*n*y/4)<2e-10
            probe = cfg["analysis_angle"]
            out.append(dict(time=dt*(i+1), measured_Y_over_n=y, measured_Z_over_n=z,
                            count_after_plus=z*np.cos(probe)-y*np.sin(probe),
                            count_after_minus=z*np.cos(probe)+y*np.sin(probe),
                            two_analyzer_difference_half=y*np.sin(probe),
                            total_density_first_mode=fourier_cos(total/n-1,pattern),
                            released_work_per_site=work))
    return out


def calc(cfg):
    table = [channels(cfg,n,o) for o in cfg["biases"] for n in cfg["lengths"]]
    # A bulk, three-dimensional Bogoliubov diagnostic of the chosen high-filling regime.
    k = 2*np.pi*(np.arange(72)+.5)/72
    part = 4*cfg["J"]*np.sin(k/2)**2
    x,y,z = np.ix_(part,part,part)
    eps3 = x+y+z
    depletion = []
    for omega in cfg["biases"]:
        lost = 0.
        for shift, cost in ((0., cfg["n"]*(cfg["U"]+cfg["U12"])),
                            (omega,cfg["n"]*(cfg["U"]-cfg["U12"]))):
            e = eps3+shift
            lost += float(np.mean(((e+cost/2)/np.sqrt(e*(e+cost))-1)/2))
        depletion.append(dict(reference=omega, noncondensed_fraction=lost/cfg["n"]))
    tests = []
    for omega in cfg["biases"]:
        L = cfg["pulse_length"]
        ref = channels(cfg,L,omega)
        coarse = propagate(cfg,L,omega,cfg["step_max"])
        fine = propagate(cfg,L,omega,cfg["step_max"]/2)
        error = max(abs(a[k]-b[k]) for a,b in zip(coarse,fine) for k in ("measured_Y_over_n","measured_Z_over_n"))
        assert error<4e-7
        expected = cfg["phase_drive"]*ref["chi_phase"]
        assert abs(fine[0]["measured_Y_over_n"]/expected-1)<.001
        assert abs(fine[0]["measured_Z_over_n"]*ref["omega_spin"]/cfg["phase_drive"]-1)<.001
        tests.append(dict(reference=omega, quarter_expected_Y_over_n=expected,
                          quarter_expected_Z_over_n=cfg["phase_drive"]/ref["omega_spin"],
                          static_nonlinear=stationary(cfg,L,omega), pulse=fine,
                          coarse_fine_max_population_difference=error))
    return dict(unpinned_density_sound=np.sqrt(cfg["J"]*cfg["n"]*(cfg["U"]+cfg["U12"])),
                unpinned_spin_sound=np.sqrt(cfg["J"]*cfg["n"]*(cfg["U"]-cfg["U12"])),
                gaussian_static_and_spectrum=table, finite_drive_checks=tests,
                gaussian_depletion_midpoint_72_cubed=depletion,
                independent_atom_counting_noise_on_half_difference=1/np.sqrt(cfg["n"]*cfg["pulse_length"]**3))


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=1e-8,rel_tol=2e-8)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    checking=parser.parse_args().check
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    rows=calc(cfg)
    dest=HERE/"results.json"
    if checking:
        assert close(rows,json.loads(dest.read_text(encoding="utf8"))), "results mismatch"
    else:
        dest.write_text(json.dumps(rows,indent=2)+"\n",encoding="utf8")
    print("3470 OK")
