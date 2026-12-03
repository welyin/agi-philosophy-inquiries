"""Four transmons, three real Ramsey traces and two reversible phase-noise alternatives."""
import argparse
import base64
import cmath
import hashlib
import json
import math
import struct
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE_MEMBER = "Zenodo/Fig3b_coherence/T2_map_2020-10-16-I6_16ns_good.dm.nc"
SOURCE_SHA256 = "567541dad991669acbddd7e35b8fe027c77e9b5d430653f5ac47f64768440812"
# Exact little-endian binary64 amplitude slices, public DOI 10.5281/zenodo.5772190.
# Keys are column indices. The last trace uses rows 100:200, the first two 0:100.
TRACES = {
    "20": "eNoBIAPf/FULyCCqp00/B10PO+LWTD8wJFHYbmVNP8iuhvHZfU0/PAJZyOaSST+vGOuXKiRGPxN/EJTyvUI/4mY0g8msQD9bWZeuNzBAP+a9IeX+kUE/iKxMYBFQQz+EmjKUfn1GP0lmJ09wMUk/sm+jGTxQSz/vHBkOewNNP+uaw51bUkw/k1tt/1BtSj8vinMR56lHP8MJJ3Mh9kQ/XWOhHrgUQj9jaMkN9QVBP8C05v2jdEA/Jq3CGIm6Qj/aDXCax2BEPyN98gMTD0g/zgHjaNthSj+3HV8UCNhMP4lzn/zabUw/xXsIBbQNSz/JNLIQbD5JP92LIWwzx0U/a93hSaeUQz89Moyt+FRBP/LRTRmcO0A/QkUw6WitQT+bnZBTOJ1DP8vQ/cruIUY/aMYhPdSZSD/dfwZq2YlKP5ENhmkG8Us/67mmzzdETD8xzMCRVCVJPwtFD1aIYEY/ySpxtAVqRT8IenJKXgtCP9lXiOLjakE/bJ6fptDsQT/M5QZgDslCP1JjyvMKUEU/dH6xl4CdRz+EMzfgBupJPyAJBIGgLEs/uBhUJgaNSz8g7nPKJ2BKP4nSuoZ3oEg/AggoSTo7Rj8cDHCdqX1DP58/bGd//kE/OWCpuBgqQT9+sAFVQdxBP6uDGQjiGkQ/GDzd680uRj9M9LdlHjVIP+y5sQchQko/clUmyuSUSz8lBJ2pI3RLPxLmytj1akk/+MIqbn3JRj8QiaTSJn9EP8IfbN82tEI/wWwLX1oeQj/tT4JCn+VBPzVZXdfcBUQ/ecAy9+rBRT9zXjKK6MNGP9YlH6h9zUk/nHQoJcIVSj8lyZMJ81hKP+z0jyB7Y0k/S7fWYdBhRz8J3uWwM9BFPxZcV2VeRkQ/CrIwjs1pQj9em5Cbf5lCPxRQJeUFSkI/++1j3k+URD9cdSxFLVdGPw82j3FTgkg/+ROy5PRhST9pthxn2VZKP4hMXEC8qEg/6LTHFcjiSD+u2DevRY5GP9HX4DAezkQ/gR+jfRcHRD+GdJdZ441CP4JNE3W+M0M/X9JqzwcbRD+pPzbjRsVEP9wGaC5zhEY/FpBRFA==",
    "100": "eNoNzo1PE2cAB2Cq6CLOaqS0kWpQSUEQVoxmyob+7t679tq7kyJTCSjUOT/SLcE4pZk2TYep3yBbRzIhs7MLWMBMgdQF6QDHt1AjETV0W7WgkTFFAkNFKzifv+BZOfmjoSCXYIpd5bjG0zD6cr8snk+wJmuu/eIQjb2z/zlaLrDo8nQVLUknaDE9VWviaSi6zd4iPQXX7dAfzVIKOT/M+aLpLIX+j9pvKGpoyIiBaXYQ3M9oG7AmaxB8GLd3p0GLMwGnhYrRQXK9oukrmkc4tSldYhcwMVPb3jIu4vA+2amlW0Xc91dP2PwiXvRXzcyLELA59a5ZtZLH7KaT1PMsPVTCa3NvOQdXwxFvUKnFwsVlHyzxM6DPMkN2F0Glsnrsw1Ea0TutSUovhaTKQsmuaQrxz6QpkVMUJJE7RlxyAqwYSRuoYvAoxvmL2s+iQpadbO3TYpM/eG7/cw63SjOVB8f0mMk6ZJ31rYDG4VAwf7eIn6fCuEypiFolBkysiNjyhgdrrDzWl8TdsTv1+HhKoWnt5JBxRbnFpOZg8S+4HO/WwPLWN6v/KQOxY/Kzy3IGAe/SdPlxguhE9ZnSChrbrhZ/V3iFQuODo3tcDhrz0k6V+44xyM/qiQ7Gshh+UhR7eqMGdX3jjfVOLczT1wMbPDqQybLivyx6jHojAp8qePQ1shN5goDahneH4/YLqDxf5ak6yCMlJO/YsYpHa1va37eieEgS/yxL83Gw2Z2Dv/+qRZTJERs+ymLujQuLuYcsTt7c0Ok2MFjwNvO2UUlwr+1qwuZCAuMcdyj/GUGTmHdt328EXyclJAWMDLqzX+UtqmfhMtal6No1sHavDoTZOPR68hss63SYb/28eChcj7GblcJaUY+agneZF7bxsFG5j3cP8yjoL2repX7/HDd8czGGR2+155N/pTosl7temlM5pL5WLGuRauFYLhEUb1icSOcPvShhkXxpT2s2xSCsJyfBPU3Ab8ejnMcEUT2j6tAIQc6xhAPkDgNeFe8eM7F48p8vt2CQRVnJoKrHpgX3U0liSw0HlWOj5fT3HGQq2ZvtnB7/A7GeXaY=",
    "380": "eNoNkH1MzHEAhykk6SiWQ2xOud16vdLbefnkft+XS0IvXooi6bJdl9AovWniSraz+6NaS2FjSUdeW1Mor5WaJq+9uLw0UsvK7M6I++vz37PP8zhbBl82mTm0yutq2TuOlqpzxXFfVGiu/fQiUKxCWbWpq/0+h/uh5LLczwwBpRPlPJLBL2v0ecwqigr7uuq/EoLOhR8lTusEXGjufX7NRsDuzWv8UqIERNGIi2mlBKNf+x3k8ykm3Gbh+AjFgQiT/Z21DKGGKyfqd3JI5gYleJhUcPcPa98xyRHUqy5+LFEhxznU8vQuxx7XbweCzAym0mXCbSXFmDheWdAlgBbZ1W14RiAts0lPNAqYWL5YVvRdgLl4T748gMB7b9HjVx4Uo312pphRgjn5D/2roxni7p3M/goO9XaXLP8QjsQ2/9qKTRzXOnj4W+uO5PjMfHCYIzNTbPz3m+FYI5k5IWGgj3p/3Okm8NOEZGZ9JNj1xuNMSTJBYdTYYP8igoPHRK12sQQ1wzEJ8mcChnMvGyfFBBWBHRpRpLXXGlqSmM+w4KqePtjP4GB/w5sKHOOKvG31lGOHXKkv38phY/T03lLKYSvmX+TlDBkZOvbhD4WXXVyf1uof7bY57JwThSZK05tWK6CpTLHNaxlB/ZDR1DeN4MXKweDiGoKSfY2FbYkUjdennTRGMCiWNyjm5TGcbjw12VBp5YbrRmZ5MpS4LCys6WKIx4BmZS1HTX9Gs+UXQ0+qPt3Hi0FakBRMxgnSVcNy6aC1q2O6RS8jUKdmtncuIZg9NfSiIZjg0D1p0pEVFN6+OqU+1uq7MTQ2KZvCcbWh3dbKuZWWOz+1iiI7Ost3tYzBdaDufs5NBnHr0YK1PQxtjtIenfXX8bz3B88YGH7XuwR4eFIkNOSEj2spup32+/iIKEIcZOrO3RRTpxRFhE2h+Hkp5byFEBiWnJVHB1Jo84VbTd8JdJVBlgXxFK9nf+oWPaFoueA6PBTGsFRRYZ7uzDA0wxhpTmbYa79Cn2rLcXdsq1a0nkKnFtZNShn+AyMHTKw="
}


def frequency(data):
    """Hann-window Fourier peak, in cycles per stored delay step."""
    mean = sum(data) / len(data)
    sample = [(v - mean) * (1 - math.cos(2 * math.pi * i / (len(data) - 1))) / 2
              for i, v in enumerate(data)]
    def strength(j):
        omega = -2j * math.pi * j / 4096
        return abs(sum(w * cmath.exp(omega * i) for i, w in enumerate(sample)))
    return max(range(58, 1844), key=strength) / 4096


def memory(t, t1, t2):
    p = math.exp(-t / t1)
    v = math.exp(-t / t2)
    markov = (1 + p + 2 * v) / 4
    static_refocused = (1 + p + 2 * math.sqrt(p)) / 4
    return [p, v, markov, static_refocused, static_refocused - markov]


def witness_time(t1, t2):
    lo, hi = 0.0, 10.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if memory(mid, t1, t2)[2] > 0.5:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def verify_member(path):
    """Optional direct extraction requires SciPy, only if the original member is supplied."""
    from scipy.io import netcdf_file
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SOURCE_SHA256
    with netcdf_file(str(path), mmap=False) as ds:
        for key, row_start in ((20, 0), (100, 0), (380, 100)):
            values = ds.variables["amplitude"].data[row_start:row_start+100, key]
            assert all(a == b for a, b in zip(values, unpack(str(key)), strict=True))
            assert ds.variables["IF frequency (Hz)"].data[key] == (80 + key / 10) * 1e6
            assert ds.variables["delay (ns)"].data[row_start] == row_start


def unpack(key):
    return struct.unpack("<100d", zlib.decompress(base64.b64decode(TRACES[key])))


def calculate():
    f1, f2, f3 = [frequency(unpack(key)) for key in ("20", "100", "380")]
    step_ns = (f1 - f2) * 1000 / (90 - 82)
    centre_mhz = 82 + 1000 * f1 / step_ns
    prediction = abs(118 - centre_mhz) * step_ns / 1000
    assert 3.8 < step_ns < 4.2 and abs(f3-prediction) < 0.003
    tau, t1, t2 = 0.6, 1.71, 0.58
    assert 1/t2 > 1/(2*t1)
    corners = [memory(tau, a, b) for a in [1.65,1.77] for b in [0.52,0.64]]
    central = memory(tau, t1, t2)
    assert central[3] > central[2] > 0.5
    # Evolve the linear part of the Bloch map; translations cancel in Bell fidelity.
    # The two resonant X operations reverse y,z, including during a static detuning.
    half = math.exp(-tau / (2*t1))
    def echo_axis(xy, z, angle, phase_decay):
        for _ in range(2):
            xy = (xy * math.sqrt(half) * phase_decay * cmath.exp(1j*angle)).conjugate()
            z = -half * z
        return xy, z
    gamma = 1/t2 - 1/(2*t1)
    for decay, expected in ((1.0, central[3]), (math.exp(-gamma*tau/2), central[2])):
        x = echo_axis(1, 0, 0.87, decay)[0].real
        y = echo_axis(1j, 0, 0.87, decay)[0].imag
        z = echo_axis(0, 1, 0.87, decay)[1]
        assert math.isclose((1+x+y+z)/4, expected, abs_tol=1e-12)
    result = {
        "source_member": SOURCE_MEMBER, "source_sha256": SOURCE_SHA256,
        "FFT_frequencies_cycles_per_stored_row_82_90_and_118_MHz": [f1,f2,f3],
        "clock_ns_per_row_from_early_82_and_90": step_ns,
        "effective_zero_IF_MHz": centre_mhz,
        "predicted_late_118_cycles_per_row": prediction,
        "residual_late_minus_predicted": f3-prediction,
        "free_wait_time_excluding_control_and_read_pulses_us": tau,
        "rates_per_us": {"population": 1/t1, "extra_phase_decay": 1/t2-1/(2*t1)},
        "waiting_model_p_v_Fbell_Fecho_static_difference": central,
        "endpoint_boxes_in_same_order": [[min(row[j] for row in corners),
                                          max(row[j] for row in corners)] for j in range(5)],
        "threshold_wait_us_for_Bell_fidelity_0.5_in_free_model": witness_time(t1,t2),
        "threshold_one_width_extremes_us": [witness_time(1.65,0.52),witness_time(1.77,0.64)],
        "max_coherence_factor_error_for_Cauchy_truncated_at_40_widths":
            2*(1-2*math.atan(40)/math.pi),
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--source-member", type=Path)
    args = parser.parse_args()
    if args.source_member:
        verify_member(args.source_member)
    data = json.dumps(calculate(), ensure_ascii=False, indent=2)
    path = HERE / "independent_results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == json.loads(data)
    else:
        path.write_text(data+"\n", encoding="utf-8")
    print("2170 independent PASS", hashlib.sha256(data.encode()).hexdigest()[:12])
