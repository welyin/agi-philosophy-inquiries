"""Weak charge transfer with both Wilson paths of the six-cell circuit."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def spectrum_rows(settings):
    source = (HERE / settings["spectrum_code"]).resolve()
    spec = importlib.util.spec_from_file_location("native_bridge", source)
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)
    old = (HERE / settings["native_bridge"]).resolve()
    native = read(old)
    device = read(old.parent / native["network"])
    paths = [bridge.spectrum(device, native["z"], winding)[0] for winding in (0, 1)]
    f, d = np.array(paths[0]).T
    fl, loop = np.array(paths[1]).T
    assert np.array_equal(f, fl) and np.all(loop >= d - 1e-13)
    return f, d, loop, device["Planck_Js"] * 1e9 / device["Boltzmann_J_per_K"]


def poisson_upper(m, cut):
    first = math.exp(-m) * m**(cut + 1) / math.factorial(cut + 1)
    assert m < cut + 2
    return first / (1 - m / (cut + 2))


def calculate(settings, count):
    f, direct, loop, temp_unit = spectrum_rows(settings)
    length, carrier = settings["window_ns"], settings["carrier_GHz"]
    pulse_area = settings["dimensionless_drive"]
    cut = settings["poisson_cut"]
    assert (cut * max(f) + max(settings["gap_GHz"]) + carrier) * length <= count / 2
    assert float(length * carrier).is_integer() and length * carrier > 1
    lag = np.arange(count) * (length / count)
    pos = (np.arange(count) + 0.5) / count - 0.5
    envelope = 0.5 * (1 + np.cos(2*np.pi*pos)) * np.cos(2*np.pi*carrier*length*pos)
    ac = np.fft.irfft(abs(np.fft.rfft(envelope, n=2*count))**2, n=2*count)[:count] / count**2
    ac[1:] *= 2
    jumps = np.exp(2j*np.pi*f[:, None]*lag) - 1
    rows = []
    for temperature in settings["temperatures_K"]:
        occ = 1 / np.expm1(temp_unit*f/temperature) if temperature else np.zeros_like(f)
        kernel = jumps + 2*occ[:, None]*jumps.real
        direct_cf = np.exp(np.einsum("i,ij->j", direct, kernel))
        loop_cf = np.exp(np.einsum("i,ij->j", loop, kernel))
        means = [float(path @ (2*occ+1)) for path in (direct,loop)]
        visibility = math.exp(-(means[1]-means[0])/2)
        tail = poisson_upper(max(means), cut)
        for gap in settings["gap_GHz"]:
            phase_lags = ac * np.exp(2j*np.pi*gap*lag)
            kd = (2*np.pi)**2 * np.sum(phase_lags*direct_cf).real
            kl = (2*np.pi)**2 * np.sum(phase_lags*loop_cf).real
            for flux in settings["phase_over_pi"]:
                factor = 1 + 2*visibility*math.cos(math.pi*flux)
                k = float(kl + factor*kd)
                error = (2*np.pi)**2 * (1+abs(factor)) * (64/count**3 + 2*tail) + 1e-10
                remainder = math.sinh(4*pulse_area)-4*pulse_area
                low = max(0., pulse_area*math.sqrt(max(0., k-error))-remainder)**2
                high = min(1., (pulse_area*math.sqrt(max(0., k+error))+remainder)**2)
                rows.append(dict(T_K=temperature,gap_GHz=gap,flux_over_pi=flux,k=k,
                                 k_error_allowance=error,finite_p=[low,high],visibility=visibility))
    single = sum(math.exp(-float(p.sum())) * float(p[np.isclose(f,5)].sum()) for p in (direct,loop))
    k_one = (2*np.pi/4)**2 * single
    return dict(rows=rows,one_photon_5GHz_k_cold_quadrature=k_one,
                peak_hop_MHz=1000*pulse_area/length,grid=count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    settings = read(HERE/"inputs.json")
    out = calculate(settings, settings["samples"])
    if args.check:
        saved = read(HERE/"results.json")
        refined = calculate(settings, settings["samples"]*2)
        for a,b,c in zip(out["rows"], saved["rows"], refined["rows"], strict=True):
            for key in ("k","finite_p","visibility","k_error_allowance"):
                assert np.allclose(a[key], b[key], rtol=1e-10, atol=1e-13)
            assert abs(a["k"]-c["k"]) < a["k_error_allowance"]
        cold = [r for r in out["rows"] if r["T_K"]==0 and r["flux_over_pi"]==0.5]
        assert cold[0]["finite_p"][1] < cold[1]["finite_p"][0]
        assert 0 < out["one_photon_5GHz_k_cold_quadrature"] <= cold[1]["k"] + 1e-12
        assert math.isclose(out["one_photon_5GHz_k_cold_quadrature"],saved["one_photon_5GHz_k_cold_quadrature"])
        assert out["grid"]==saved["grid"] and out["peak_hop_MHz"]==saved["peak_hop_MHz"]
        print("3917: two grids, both Wilson paths, 18 transfer forecasts checked")
    else:
        print(json.dumps(out, indent=2, allow_nan=False))


if __name__=="__main__":
    main()
