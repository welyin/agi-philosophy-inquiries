"""Finite-scale null directions with singlet quark-gluon evolution, DGP (42),(45)."""
import argparse
import hashlib
import json
from decimal import Decimal as D, localcontext
from pathlib import Path


HERE = Path(__file__).resolve().parent
ORDERS = (3, 7, 15, 31, 63)


def singlet(n):
    nf, ca, cf, tf = D(4), D(3), D(4)/3, D(1)/2
    h = sum(D(1)/k for k in range(2,n+2))
    k = D(n)
    qq = cf*(D(1)/2 - 1/((k+1)*(k+2)) + 2*h)
    qg = -nf*tf*(k*k+3*k+4)/(k*(k+1)*(k+2))*k/3
    gq = -2*cf*(k*k+3*k+4)/((k+1)*(k+2)*(k+3))*3/k
    gg = ca*(D(1)/6-2/(k*(k+1))-2/((k+2)*(k+3))+2*h)+2*nf*tf/3
    gamma = (qq+gg-((qq-gg)**2+4*qg*gq).sqrt())/2
    gluon = (gamma-qq)/qg  # choose quark Gegenbauer coefficient 1
    assert abs(gq+gg*gluon-gamma*gluon) < D("1e-75")
    beta0 = 11-2*nf/3
    return 2*gamma/beta0, gluon


def solve(rows, rhs):
    mat = [list(row)+[val] for row,val in zip(rows,rhs)]
    for i in range(len(rows)):
        pivot = max(range(i,len(rows)),key=lambda r:abs(mat[r][i]))
        mat[i],mat[pivot]=mat[pivot],mat[i]
        divisor = mat[i][i]
        assert divisor != 0
        mat[i] = [v/divisor for v in mat[i]]
        for j in range(len(rows)):
            if j != i:
                weight = mat[j][i]
                mat[j] = [a-weight*b for a,b in zip(mat[j],mat[i])]
    return [row[-1] for row in mat]


def integral(power, low, high):
    if power == 0:
        return high-low
    return ((-power*low).exp()-(-power*high).exp())/power


def clean(obj):
    if isinstance(obj,D):
        return float(f"{obj:.12g}")
    if isinstance(obj,list):
        return [clean(v) for v in obj]
    if isinstance(obj,dict):
        return {k:clean(v) for k,v in obj.items()}
    return obj


def calculate():
    qs = list(map(D,("8.92","10.93","13.37","17.23","24.25")))
    pi = D("3.141592653589793238462643383279502884197169399375105820974944592307816406286208998628")
    scales = [(1+D(".25")*(D(25)/3)/(4*pi)*(q/qs[0]).ln()).ln() for q in qs]
    assert abs(singlet(1)[0]) < D("1e-80")
    modes = [singlet(n) for n in ORDERS]
    exponents = [part[0] for part in modes]
    rows = [[(-s*p).exp() for p in exponents] for s in scales]
    coeff = solve(rows,[-D(1)]*5)
    assert max(abs(1+sum(a*b for a,b in zip(row,coeff))) for row in rows)<D("1e-75")
    budget = sum(map(abs,coeff))
    # Independent finite window example: two fully coherent amplitudes, intensity integrated.
    bands = [(scales[-1]*i/5, scales[-1]*(i+1)/5) for i in range(5)]
    p3 = exponents[0]
    def interference(p,a,b):
        return integral(p,a,b)+integral(p+p3,a,b)
    weights = [[interference(p,a,b) for p in exponents] for a,b in bands]
    target = [-interference(D(0),a,b) for a,b in bands]
    bcoef = solve(weights,target)
    amplitude, power = [D(1),*bcoef], [D(0),*exponents]
    band_points = []
    for a,b in bands:
        baseline = (b-a)+2*integral(p3,a,b)+integral(2*p3,a,b)
        cross = sum(c*interference(p,a,b) for c,p in zip(amplitude,power))
        norm = sum(c*d*integral(p+q,a,b) for c,p in zip(amplitude,power)
                   for d,q in zip(amplitude,power))
        hi,lo = (baseline+2*cross+norm)/(b-a),(baseline-2*cross+norm)/(b-a)
        assert abs(hi-lo)<D("1e-70") and norm>0
        band_points.append(hi)
    # Accessible asymptotic component: use only n=1 + five higher minus-branch modes.
    sixth_q = D(100)
    sixth_s = (1+D(".25")*(D(25)/3)/(4*pi)*(sixth_q/qs[0]).ln()).ln()
    sixth_diff = 1+sum(a*(-sixth_s*p).exp() for a,p in zip(coeff,exponents))
    return clean({"response_model":"LO nf=4, alpha_s(sqrt(8.92))=0.25; simulated reduced amplitudes",
        "sample_Q_squared_GeV2":qs, "evolution_coordinates":scales,
        "singlet_odd_orders":list(ORDERS),"eigen_exponents_lower_branch":exponents,
        "gluon_to_quark_in_authors_normalization":[part[1] for part in modes],
        "conserved_n1_gluon_to_quark":singlet(1)[1],
        "null_direction":{"constant_component":1,"tail_amplitudes":coeff,
            "tail_l1":budget,"minimax_error_floor_given_tail_l1_at_most_one":1/budget,
            "difference_against_zero_at_sixth_Q_squared_100":sixth_diff},
        "five_synthetic_uniform_s_bins":{"cross_term_weight":"1+exp(-lambda3*s); baseline reduced amplitude",
            "tail_coefficients":bcoef,"identical_five_bin_mean_intensities":band_points,
            "difference_in_constant_component_between_branches":2}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    with localcontext() as ctx:
        ctx.prec=95
        data=(json.dumps(calculate(),indent=2)+"\n").encode()
    out=HERE/"independent_results.json"
    if parser.parse_args().check or out.exists():
        if data != out.read_bytes():
            raise SystemExit("2406 independent result mismatch")
    else:
        with out.open("xb") as stream:
            stream.write(data)
    print("2406 independent",hashlib.sha256(data).hexdigest()[:12])
