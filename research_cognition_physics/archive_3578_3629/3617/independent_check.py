"""Finite ring, energy-dependent Peierls phase and a local, zero-wave-vector flip."""
import json
import math
from pathlib import Path
import sys
import numpy as np

OUT = Path(__file__).with_name("independent_results.json")


def compute():
    size, hopping, eta, duration = 512, 1.0, 0.9, 3.0
    lo, hi = 0.15, 0.65
    mid = (lo + hi) / 2
    gap = hi - lo
    width = 0.06
    k = 2 * np.pi * np.fft.fftfreq(size)
    x = np.arange(size)

    def band(p, r):
        return r + 2*hopping*(1-np.cos(p-eta*r))

    def packet(pc):
        d = np.angle(np.exp(1j*(k-pc)))
        a = np.exp(-d**2/(4*width**2)-1j*k*(size//2))
        return a / np.linalg.norm(a)

    def in_position(a):
        return np.fft.ifft(a, norm="ortho")

    def act(position, r):
        phase = np.exp(1j*eta*r)
        return ((r+2*hopping)*position -
                hopping*(phase*np.roll(position, 1) + phase.conjugate()*np.roll(position, -1)))

    rows = []
    for speed in (-0.6, 0.0, 0.6):
        k0 = math.asin(speed/(2*hopping))
        entries = []
        for r in (lo, hi):
            pc = k0 + eta*r
            a = packet(pc)
            np.testing.assert_allclose(act(in_position(a), r), in_position(band(k,r)*a), atol=1e-13)
            evolved = in_position(a*np.exp(-1j*band(k,r)*duration))
            center_speed = (x @ (abs(evolved)**2-abs(in_position(a))**2)) / duration
            phase_of_shift = np.angle(np.sum(abs(a)**2 * np.exp(1j*k)))
            np.testing.assert_allclose(center_speed, speed*np.exp(-width**2/2), atol=1e-12)
            entries.append(dict(r=r, canonical_momentum=phase_of_shift, centroid_velocity=center_speed))
        pc = k0 + eta*mid
        a = packet(pc)
        psi1 = in_position(a*np.exp(-1j*duration*band(k,lo)))
        psi2 = in_position(a*np.exp(-1j*duration*band(k,hi)))
        fringe = np.vdot(psi1, psi2)
        finite_rate = (band(pc,hi)-band(pc,lo))/gap
        np.testing.assert_allclose(finite_rate, 1-eta*speed*np.sinc(eta*gap/(2*np.pi)), atol=1e-13)
        rows.append(dict(central_speed=speed, states=entries, infinitesimal_rate=1-eta*speed,
                         finite_gap_plane_wave_rate=float(finite_rate),
                         ramsey_rate=-np.angle(fringe)/(gap*duration), visibility=abs(fringe),
                         p_second_pulse_X=(1+fringe.real)/2,
                         p_second_pulse_Y=(1+fringe.imag)/2))
    return dict(size=size,J=hopping,eta=eta,T=duration,sigma_k=width,rows=rows,
                loop_phase_difference_mod_2pi=float(np.angle(np.exp(1j*size*eta*gap))),
                delta_p_per_delta_r=eta)


def verify(a,b):
    if isinstance(a,dict):
        assert set(a) == set(b)
        for key in a:
            verify(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for sample, stored in zip(a,b):
            verify(sample,stored)
    else:
        assert math.isclose(a,b,rel_tol=2e-10,abs_tol=1e-12), (a,b)


if __name__ == "__main__":
    values=compute()
    if "--check" in sys.argv:
        verify(values,json.loads(OUT.read_text(encoding="utf-8")))
        print("3617 independent OK")
    else:
        OUT.write_text(json.dumps(values,indent=2)+"\n",encoding="utf-8")
