"""Full-link Taylor coefficients and two real charge windows on the periodic circuit."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def difference(a, axis, adjoint=False):
    return np.roll(a, 1 if adjoint else -1, axis=axis) - a


def curl(a, adjoint=False):
    sign = -1 if adjoint else 1
    return np.stack([sign * (difference(a[(j+2)%3], (j+1)%3, adjoint)
                             - difference(a[(j+1)%3], (j+2)%3, adjoint)) for j in range(3)])


def integer_stiffness(a):
    faces = curl(a)
    return curl(np.stack([12*faces[j] + difference(difference(faces[j], j), j, True)
                          for j in range(3)]), True)


def lattice_moments(length, source):
    initial = np.zeros((3, length, length, length), dtype=object)
    initial[source] = 1
    moments = [initial]
    first = np.full(initial.shape, -1)
    first[initial != 0] = 0
    for degree in range(1, 21):
        moments.append(integer_stiffness(moments[-1]))
        if np.any(first < 0):
            first[(first < 0) & (moments[-1] != 0)] = degree
    return moments, first


def decompose(length, lam, direction, offset):
    # Forward differences on the actual oriented links; no half-cell phases omitted.
    weights, spec, aa, bb = [], [], [], []
    harmonic = (direction == 0) / length**3
    longitudinal = 0.0
    for m in itertools.product(range(length), repeat=3):
        if not any(m):
            continue
        k = (2*np.pi/length) * np.array(m)
        d = np.exp(1j*k) - 1
        skew = np.cross(d, np.eye(3)).T
        vals, q = np.linalg.eigh(skew.conj().T @ np.diag(1+lam*abs(d)**2) @ skew)
        spatial = np.exp(1j * (k @ offset))
        longitudinal += (spatial * d[direction]*d[0].conjugate()/(abs(d)@abs(d))).real / length**3
        for j in (1, 2):
            weights.append((spatial * q[direction,j]*q[0,j].conjugate()).real / length**3)
            spec.append(math.sqrt(vals[j]))
            aa.append(abs(q[0,j])**2 / length**3)
            bb.append(abs(q[direction,j])**2 / length**3)
    # Summing k and -k makes real projectors at equal frequency, including degeneracies.
    return tuple(map(np.array, (spec, weights, aa, bb))) + (longitudinal+harmonic,)


def run_probe(config, dev, z_bounds, moments, index, ascale):
    z = config["z_nominal"]
    axis, *offset = index
    spec, weights, aa, bb, zero = decompose(dev["cells_per_axis"], dev["lambda"], axis, offset)
    assert abs(weights.sum() + zero - int(index == (0,0,0,0))) < 1e-12
    coefs = [int(moment[index]) for moment in moments]
    k = next(i for i, coefficient in enumerate(coefs) if coefficient)
    for i in range(1, 7):
        np.testing.assert_allclose(weights @ spec**(2*i), coefs[i]/12**i,
                                   atol=5e-9, rtol=1e-10)

    def phase_absolute(t):
        u = ascale*abs(t)
        return z*(u*zero + weights @ (np.sin(u*spec)/spec))

    def four_windows(a0, a1, b0, b1):
        return (phase_absolute(a1-b0) + phase_absolute(a0-b1)
                - phase_absolute(a1-b1) - phase_absolute(a0-b0))/2

    def slope_over(t):
        # Absolute upper bound on dG/dt throughout [0,t] using exact spatial moments.
        u = ascale*t
        series = sum(abs(c)*u**(2*i)/(12**i*math.factorial(2*i))
                     for i,c in enumerate(coefs))
        norm_limit = 16  # curl norm^2 <= 12, plaquette weight <= 4/3
        tail = (u*math.sqrt(norm_limit))**(2*len(coefs))/math.factorial(2*len(coefs))
        return z*ascale*(series + tail)

    def read_window(t, delay):
        a0, a1, b0, b1 = 0, t, delay, delay+t
        central = four_windows(a0,a1,b0,b1)
        # Each of the four cross-clock differences varies by <= 2 jitter.
        jitter = config["endpoint_timestamp_halfwidth_ps"]
        err_clock = jitter * sum(slope_over(abs(d)+2*jitter) for d in
                                   [a1-b0,a0-b1,a1-b1,a0-b0])
        zlo, zhi = z_bounds
        err = abs(central)*max(1-zlo/z,zhi/z-1) + err_clock*zhi/z
        phase_per_impulse = z/(2*spec)
        wa = np.exp(1j*spec*ascale*a1) - np.exp(1j*spec*ascale*a0)
        wb = np.exp(1j*spec*ascale*b1) - np.exp(1j*spec*ascale*b0)
        symplectic = weights @ (phase_per_impulse*(wa.conj()*wb).imag)
        th = 1/np.tanh(dev["Planck_Js"]*dev["f0_Hz"]*spec / (2*dev["Boltzmann_J_per_K"]*0.55))
        # Tr D(A), Tr D(B) and Tr D(A+B); total covariance evaluated on each frequency group.
        ra = th*phase_per_impulse*abs(wa)**2
        rb = th*phase_per_impulse*abs(wb)**2
        rc = th*phase_per_impulse*(wa.conj()*wb).real
        min_visibility = math.exp(-max(aa@ra, bb@rb, aa@ra+bb@rb+2*weights@rc)/2)
        return {"joint_phase_rad": central, "clock_and_z_halfwidth_joint_rad": err,
                "interval_excludes_zero_with_readout": bool(abs(central)>err+config["conditional_phase_readout_halfwidth_rad"]),
                "Weyl_imaginary_product_rad": symplectic, "earlier_A_local_conditional_phase_rad": central+symplectic,
                "later_B_local_conditional_phase_rad": central-symplectic,
                "hot_min_three_reference_visibilities_ideal": min_visibility}

    holds = [read_window(t, 0) for t in config["registered_hold_ps"]]
    for t, row in zip(config["registered_hold_ps"], holds):
        u = t*ascale
        approx = z*sum((-1)**i*c*u**(2*i+1)/(12**i*math.factorial(2*i+1))
                     for i,c in enumerate(coefs))
        assert abs(approx-row["joint_phase_rad"]) < 3e-13
    staggered = read_window(config["delayed_hold_ps"], config["delay_second_window_ps"])
    disjoint = read_window(20, 25)
    assert abs(disjoint["earlier_A_local_conditional_phase_rad"]) < 2e-15
    return {"first_nonzero_power_u":2*k+1,"integer_moment_at_first_power":coefs[k],
            "coefficient_per_z_exact":str_fraction((-1)**k*coefs[k], 12**k*math.factorial(2*k+1)),
            "static_interaction_MHz":dev["f0_Hz"]*z*zero/1e6,
            "synchronous":holds,"second_delayed_5ps":staggered,"nonoverlap_25ps":disjoint}


def str_fraction(a, b):
    gcd = math.gcd(a,b)
    return f"{a//gcd}/{b//gcd}"


def compute():
    config = read(HERE/"inputs.json")
    dev = read(HERE/config["device"])
    assert dev["lambda"] == 1/12
    length = dev["cells_per_axis"]
    src = (config["source_axis"], *config["source_site"])
    assert src == (0,0,0,0)
    bounds = read(HERE/config["impedance_range"])["absolute_z_interval"]
    moments, first = lattice_moments(length, src)
    powers, counts = np.unique(first, return_counts=True)
    assert powers[0] >= 0, "Some links require an exact all-orders zero proof"
    rows = {}
    for name, axis, site in config["probes"]:
        rows[name] = run_probe(config,dev,bounds,moments,(axis,*site),2*math.pi*dev["f0_Hz"]*1e-12)
    prior=read(HERE/config["adjacent_reference"])
    np.testing.assert_allclose(rows["parallel_row_1"]["static_interaction_MHz"],prior["conditional_gap_MHz"])
    return {"all_648_edges_first_power_and_count":{str(2*j+1):int(n) for j,n in zip(powers,counts)},
            "results_by_probe":rows}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for v,w in zip(a,b):
            compare(v,w)
    elif isinstance(a,(float,np.floating)):
        np.testing.assert_allclose(a,b,atol=3e-13,rtol=1e-10)
    else:
        assert a==b


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args=parser.parse_args()
    result=compute()
    if args.check:
        compare(result,read(HERE/"results.json"))
        print("3761 integer coefficients, Fourier phases and two ordered gates agree")
    else:
        print(json.dumps(result,indent=2,allow_nan=False))
