"""Independent single-electron heat bounds on the original SINIS sample."""
import argparse
import cmath
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from zipfile import ZipFile


MEMBER = "Data_for_FPC_by_an_electron_turnstile/Fig4/Fig4dData.csv"
MEMBER_SHA = "eab140c5606c1995e7ae249beaa8a440a93b29341b614a25737f827cd1709151"
POWER = [2.11803666278807, 2.27591641955059, 2.34604183232701, 2.35669045368993]


def verify_source(path):
    with ZipFile(path) as source:
        data = source.read(MEMBER)
    assert sha256(data).hexdigest() == MEMBER_SHA
    rows = list(csv.reader(data.decode("utf-8-sig").splitlines()))
    assert len(rows) == 201 and float(rows[100][0]) == 0
    assert [float(rows[100][i]) for i in (1, 3, 5, 7)] == POWER


def mean_q(y):
    if y < 1:
        raise ValueError("hard-gap emission needs y >= 1")
    if y == 1:
        return 1.
    return (y + math.acosh(y)/math.sqrt((y-1)*(y+1)))/2


def inverse_q(q):
    low, high = 1., 2*q
    for _ in range(80):
        mid = (low+high)/2
        if mean_q(mid) < q:
            low = mid
        else:
            high = mid
    return (low+high)/2


def simpson(func, low, high, n):
    h = (high-low)/n
    return h/3*(func(low)+func(high)+
                4*sum(func(low+j*h) for j in range(1,n,2))+
                2*sum(func(low+j*h) for j in range(2,n,2)))


def warm_q(y, temperature, steps):
    # Particle–hole version of SI (S4). Units are Delta; a positive E heats S.
    kT = 86.17333262*temperature/208
    def f(x):
        tail = math.exp(-abs(x)/kT)
        return (tail if x>=0 else 1)/(1+tail)
    def kernel(e):
        z = complex(e,.000275)
        dos = abs((z/cmath.sqrt(z*z-1)).real)
        return dos*f(-e)*f(e-y)
    def moment(order):
        val = 0.
        for sign in (-1,1):
            for dir_, end in [(-1,1.),(1,3.)]:
                def integrand(u):
                    e = sign*(1+dir_*u*u)
                    return 2*u*e**order*kernel(e)
                val += simpson(integrand,0,end,steps)
        return val
    return moment(1)/moment(0)


def run():
    table = []
    for f, heat in zip([30,60,80,160],POWER):
        work = [2*heat-2,2*inverse_q(heat/2)]
        table.append({"f_MHz":f,"reported_heat_over_gap_per_cycle":heat,
                      "necessary_work_over_gap_if_mean_two":work})
    h_low,h_high = POWER[0],POWER[-1]
    lo,hi = 0.,.10
    for _ in range(70):
        error = (lo+hi)/2
        if 2*(h_high-error)-2 > 2*inverse_q((h_low+error)/2):
            lo=error
        else:
            hi=error

    # Timing-and-count example; independent marginal rate is identical for both filters.
    y = 2.
    def electron_energy(z):
        return math.sqrt(1+(y*y-1)*z*z)
    marks_plus = 2*(y**3-1)/(3*(y*y-1))
    marks_minus = 2*mean_q(y)-marks_plus
    for weight, expected in [(lambda z:2*z,marks_plus),(lambda z:2*(1-z),marks_minus)]:
        assert math.isclose(simpson(weight,0,1,512),1,abs_tol=1e-12)
        assert math.isclose(simpson(lambda z:weight(z)*electron_energy(z),0,1,512),
                            expected,abs_tol=1e-11)
    for yy in [1.1,1.5,2.]:
        cutoff = math.sqrt(yy*yy-1)
        measured = simpson(lambda z:math.sqrt(1+z*z),0,cutoff,1024)/cutoff
        assert math.isclose(measured,mean_q(yy),abs_tol=1e-12)
        # Integration by parts from the held-gate charge escape rate Gamma(y).
        rapidity = math.acosh(yy)
        area = simpson(lambda t:math.sinh(t)**2,0,rapidity,1024)
        assert math.isclose(mean_q(yy),yy-area/cutoff,abs_tol=1e-12)
    warm = []
    for yy in [1.1,1.5,2.]:
        val = warm_q(yy,.117,2048)
        assert math.isclose(val,warm_q(yy,.117,1024),abs_tol=2e-7)
        warm.append({"detuning_over_gap":yy,"hard_zero_T":mean_q(yy),
                     "Dynes_000275_both_117mK":val})
    m = 1.5
    limited_bounds = [mean_q(m), (mean_q(1.1)+mean_q(1.9))/2]
    return {"doi":"10.1038/s41565-021-01053-5","Zenodo":"10.5281/zenodo.5727157",
            "csv_member":MEMBER,"csv_sha256":MEMBER_SHA,
            "row_one_based":101,"observed_columns_one_based":[2,4,6,8],
            "zero_bias_counts_and_gate_work_are_future_reads":table,
            "central_minimum_growth_160_minus_30_in_gaps":
                table[-1]["necessary_work_over_gap_if_mean_two"][0]-
                table[0]["necessary_work_over_gap_if_mean_two"][1],
            "max_equal_absolute_heat_tolerance_for_disjoint_bounds":(lo+hi)/2,
            "common_scale_needed_for_mean_two_at_30MHz":2/h_low,
            "growth_lower_at_common_gain_1p05_using_gap_tangent":2+1.05*(2*h_high-3*h_low),
            "fixed_mean_1p5_window_1p1_to_1p9_heat_per_jump":limited_bounds,
            "warm_kernel_not_a_measured_electronic_temperature":warm,
            "hypothetical_gate_filters_at_y2":{
                "heat_per_jump_low_high":[marks_minus,marks_plus],
                "two_jump_difference_gaps":2*(marks_plus-marks_minus),
                "two_jump_difference_u_eV":208*2*(marks_plus-marks_minus)}}


def rounded(x):
    if isinstance(x,float):
        return round(x,11)
    if isinstance(x,list):
        return [rounded(v) for v in x]
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    return x


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-zip",type=Path)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    if args.source_zip:
        verify_source(args.source_zip)
    data=(json.dumps(rounded(run()),indent=2,sort_keys=True)+"\n").encode()
    target=Path(__file__).with_name("independent_results.json")
    if args.check:
        if target.read_bytes()!=data:
            raise SystemExit("different from independent_results.json")
    else:
        target.write_bytes(data)
    print("2302 independent",sha256(data).hexdigest()[:12])
