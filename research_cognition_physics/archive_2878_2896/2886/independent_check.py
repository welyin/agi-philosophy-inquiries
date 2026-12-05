"""Check the regional relative purity with interior sine and exterior dual trials."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
LY, LZ, W = 128.0, 16.0, 2.0
D, ETA = 6.0, 0.3


def times_two(count):
    factors = np.full(count + 1, 2.0)
    factors[0] = 1.0
    return factors


def bump_cdf(position):
    """CDF of four independent unit uniforms translated to have zero mean."""
    inside = np.abs(position) < 2
    x = position[inside] + 2
    out = np.where(position >= 2, 1.0, 0.0)
    out[inside] = sum((-1)**j * math.comb(4, j) * np.maximum(x-j, 0)**4
                      for j in range(5)) / 24
    return out


def physical_fft(nz):
    count = 65536
    z = np.arange(count) * LZ/count
    profile = bump_cdf((z-1)/ETA) - bump_cdf((z-7)/ETA)
    sp = np.fft.rfft(profile)/count
    exact = (D/LZ * np.sinc(np.arange(nz+1)*D/LZ)
             * np.sinc(np.arange(nz+1)*ETA/LZ)**4)
    return sp[:nz+1], float(np.max(np.abs(abs(sp[:nz+1])-abs(exact))))


def dy_matrices(z_freq, ny):
    indices = np.arange(ny+1)
    ky = 2*np.pi*indices/LY
    norm = LY/W * 151/315
    weights = times_two(ny)*np.sinc(indices*W/LY)**8 / norm
    # Avoid allocating the full two-dimensional table.
    direct, inverse = [], []
    for block in np.array_split(z_freq, 32):
        frequencies = np.sqrt(1 + ky[:, None]**2 + block**2)
        direct.extend(weights @ frequencies)
        inverse.extend(weights @ (1/frequencies))
    cy = (LY/(np.pi*W))**8 / norm
    mass_tail = 2*cy/(7*ny**7)
    ky_tail = 2*cy*(2*np.pi/LY)/(6*ny**6)
    return np.array(direct), np.array(inverse), mass_tail, ky_tail


def sine_profile_exponent(z_freq, direct, ytail, ktail):
    """One explicit compact half-box field, optimized in a finite trial set."""
    margin = 0.025
    span = 8-2*margin
    odd = np.arange(1, 22, 2)
    harmonic = odd*np.pi/span
    # Real Fourier coefficients after moving the origin to the centre.
    phases = (-1)**((odd-1)//2)
    left = (z_freq[:, None]-harmonic)*span/(2*np.pi)
    right = (z_freq[:, None]+harmonic)*span/(2*np.pi)
    basis = (np.sinc(left)+np.sinc(right))*phases*span/(2*LZ)
    weights = times_two(len(z_freq)-1)*direct
    gram = basis.T @ (weights[:, None]*basis)
    coeff = np.linalg.solve(gram, basis[0])
    spec = basis @ coeff
    energy = float(np.dot(weights, spec**2))
    overlap = float(np.dot(basis[0], coeff))
    l2 = span/(2*LZ)*np.dot(coeff, coeff)
    nz = len(z_freq)-1
    assert z_freq[-1] > 2*harmonic[-1]
    bound = LZ/np.pi**2 * np.dot(np.abs(coeff), harmonic)
    rms_y = math.sqrt(210/(151*W*W))
    z_tail = 2*bound**2*((1+rms_y)/(3*nz**3) + (2*np.pi/LZ)/(2*nz**2))
    y_tail = l2*((1+z_freq[-1])*ytail + ktail)
    return dict(odd_sines=odd.tolist(), margin=margin, weights=coeff.tolist(),
                overlap=overlap, energy_partial=energy, omitted_bound=z_tail+y_tail,
                exponent_lower=0.5*overlap**2/(energy+z_tail+y_tail+1e-10))


def entropy(b):
    return -math.log1p(0.5*math.expm1(-b))


def finite_lattice(spacing):
    """Solve the full periodic inverse-frequency problem by exterior minimization."""
    ny, nz = round(LY/spacing), round(LZ/spacing)
    y = np.minimum(np.arange(ny), ny-np.arange(ny))*spacing/W
    profile = (np.maximum(2-y, 0)**3 - 4*np.maximum(1-y, 0)**3)/6
    py = abs(np.fft.fft(profile))**2/(ny*np.dot(profile, profile))
    ky = 2/spacing * np.sin(np.pi*np.arange(ny)/ny)
    kz = 2/spacing * np.sin(np.pi*np.arange(nz)/nz)
    coords = np.arange(nz)
    diffs = (coords[:, None]-coords) % nz
    n = nz//2
    inside = np.ones(n)/np.sqrt(nz)
    bs = []
    for k in range(ny//2+1):
        kernel = np.fft.ifft(1/np.sqrt(1+ky[k]**2+kz**2)).real[diffs]
        rhs = kernel[n:, :n] @ inside
        opt = np.linalg.solve(kernel[n:, n:], -rhs)
        extended = np.r_[inside, opt]
        bs.append(extended @ kernel @ extended)
    folded = py[:ny//2+1].copy()
    folded[1:-1] += py[:ny//2:-1]
    return entropy(0.5*float(np.dot(folded, bs)))


def run():
    ny, nz = 900, 2630
    n = np.arange(nz+1)
    kz = n*2*np.pi/LZ
    wt = times_two(nz)
    direct, inverse, ytail, ktail = dy_matrices(kz, ny)
    blob, fft_error = physical_fft(nz)
    h = float(np.dot(wt*abs(blob)**2, direct))
    d = float(blob[0].real)
    b0 = 0.5*d**2/h
    primal = sine_profile_exponent(kz, direct, ytail, ktail)
    # Region and complement differ by half a period. Subtract a fixed amount
    # of exterior source, which has no effect on any interior trial overlap.
    half = 0.5*np.sinc(n/2)
    half[2::2] = 0.0
    dual = 0.08
    ext = (1+dual)*half
    ext[0] = (1-dual)/2
    dual_form = float(np.dot(wt*ext**2, inverse))
    dual_tail = (1+dual)**2 * LZ/(2*np.pi**3*nz**2) + (1+dual**2)*ytail/2
    b_max = 0.5*(dual_form+dual_tail+1e-10)
    b_min = primal["exponent_lower"]
    x0 = math.exp(-h)
    x1 = x0*math.cos(d)
    lattice = {str(a):finite_lattice(a) for a in (0.5, 0.25, 0.125)}
    assert fft_error < 2e-14 and abs(d-0.375) < 1e-14
    assert 0.15 < b0 < b_min < b_max < 0.207
    assert all(0.09 < value < 0.1 for value in lattice.values())
    return dict(positive_cuts=[ny,nz], energy_from_real_space_fft=h,
                max_probe_fourier_amplitude_error=fft_error, probe_overlap=d,
                probe_exponent=b0, idle_on_visibility=[x0,x1], primal=primal,
                exterior_fixed_coefficient=dual, dual_form_partial=dual_form,
                dual_tail=dual_tail, joint_exponent_interval=[b_min,b_max],
                joint_excess_S2_nats=[entropy(b_min),entropy(b_max)],
                single_excess_S2_nats=[entropy(b_min/2),entropy(b_max/2)],
                finite_lattice_S2_via_exterior=lattice)


def compare(saved, fresh):
    if isinstance(saved, dict):
        assert set(saved) == set(fresh)
        for key, value in saved.items():
            compare(value, fresh[key])
    else:
        assert np.allclose(saved, fresh, rtol=3e-12, atol=5e-13)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true", help="verify the saved results (default)")
    args = parser.parse_args()
    out = run()
    output = HERE/"independent_results.json"
    if args.write:
        output.write_text(json.dumps(out, indent=2, ensure_ascii=False)+"\n",encoding="utf8")
    else:
        compare(json.loads(output.read_text(encoding="utf8")), out)
    print(out["joint_excess_S2_nats"],out["idle_on_visibility"],out["finite_lattice_S2_via_exterior"])
