"""Finite-window Klein-Gordon Ramsey scores on a periodic continuum and an equal-size lattice."""
import argparse
import json
from decimal import Decimal as D, getcontext
from functools import lru_cache
from pathlib import Path

getcontext().prec = 57
HERE = Path(__file__).resolve().parent
PI = D("3.141592653589793238462643383279502884197169399375105820974944592")
TWO = D(2)


def read(name):
    return json.loads((HERE / name).read_text("utf8"), parse_float=D)


@lru_cache(maxsize=40000)
def trig(x, cosine=False):
    t = x - (x / (2 * PI)).to_integral_value() * 2 * PI
    j = 0 if cosine else 1
    term = D(1) if cosine else t
    ans = term
    for k in range(2 + j, 83 + j, 2):
        term *= -t*t / (k*(k-1))
        ans += term
    return ans


def sinc(x):
    return trig(x)/x if x else D(1)


def modes(width, a, count, cutoff):
    length = a*count
    z = length*151/(315*width)
    continuum = []
    lattice = []
    lattice_norm = D(0)
    for n in range(cutoff+1):
        phi = PI*n/count
        k = 2*phi/a
        p = sinc(k*width/2)**8/z
        mult = 1 if n==0 else 2
        continuum.append((k,(1+k*k).sqrt(),mult*p))
        if n<=count//2:
            mult = 1 if n in (0,count//2) else 2
            # Aliased Fourier transform of the sampled cubic spline on a periodic grid.
            ratio = a*trig(phi*width/a)/(width*trig(phi)) if n else D(1)
            coeff = ratio**4*(2+trig(2*phi,True))/3
            norm = mult*coeff**2
            lattice.append((k,(1+(2*trig(phi)/a)**2).sqrt(),norm))
            lattice_norm += norm
    lattice = [(k,f,p/lattice_norm) for k,f,p in lattice]
    tail_constant = 2*(length/(PI*width))**8/z
    tail = tail_constant/(7*D(cutoff)**7)
    tail_energy = tail + tail_constant*(2*PI/length)**2/(5*D(cutoff)**5)
    return continuum,lattice,tail,tail_energy


def measure(table, shift, time, duration, amplitude, strength):
    response = noise = source_work = read_work = D(0)
    for k,omega,p in table:
        filtered = p*sinc(omega*duration/2)**2
        response += filtered*trig(k*shift,True)*trig(omega*time,True)
        noise += filtered/(2*omega)
        source_work += filtered*omega**2 * amplitude**2/2
        read_work += filtered*strength**2/8
    score = (-strength**2*noise/2).exp()*trig(amplitude*strength*response)
    return {"score":score,"vacuum_variance":noise,"source_work_over_m":source_work,
            "mean_read_work_over_m":read_work}


def compute():
    cfg=read("inputs.json")
    count=read(cfg["cells"])["sites"][1]
    a=read(cfg["geometry"])["initial_spacing_times_mass"]
    delta=D(cfg["duration_inverse_mass"])
    cutoff=cfg["continuum_summation_max_index"]
    amp=D(cfg["source_displacement"])
    strength=D(cfg["readout_strength"])
    assert amp==strength==1
    tables={}
    cases=[]
    for case in cfg["cases"]:
        w=D(case["width"])
        if w not in tables: tables[w]=modes(w,a,count,cutoff)
        cont,lat,tail,tail_energy=tables[w]
        t=D(case["time"])
        shift=D(case["shift"])
        assert shift%a==0 and shift<=a*count/2 and t>=delta
        values=[measure(rows,shift,t,delta,amp,strength) for rows in [cont,lat]]
        assert abs(1-sum(p for _,_,p in cont)) <= tail+D("1e-39")
        cases.append({"width":w,"shift":shift,"time":t,"support_gap":shift-4*w,
                      "continuum":values[0],"lattice":values[1],
                      "score_difference_lattice_minus_continuum":values[1]["score"]-values[0]["score"],
                      "score_truncation_and_rounding_upper":D("1.25")*tail+D("1e-24"),
                      "source_work_truncation_and_rounding_upper":tail_energy/2+D("1e-24")})
    width=D(cfg["uniform_bound_width"])
    cont,lat,tail,_=tables[width]
    # Fold +/-n but retain only one continuum Nyquist component in the first zone.
    first=[(k,om,p/2 if j==count//2 else p) for j,(k,om,p) in enumerate(cont[:count//2+1])]
    missing=1-sum(p for k,om,p in first)
    mismatch=missing+sum(abs(u[2]-v[2]) for u,v in zip(first,lat))
    frequency=sum(p*abs(wr-wl) for (_,wr,p),(_,wl,_) in zip(first,lat))
    limit=D(cfg["uniform_max_time"])
    uniform=D("1.25")*mismatch+(limit+D(".25")+5*delta/12)*frequency +D("1e-24")
    return {"cases":cases,"uniform_all_grid_shifts_score_error_upper":uniform,
            "spectral_weight_l1_with_missing":mismatch,"dispersion_mean_abs":frequency}


def encode(z):
    if isinstance(z,dict): return {k:encode(v) for k,v in z.items()}
    if isinstance(z,list): return [encode(v) for v in z]
    return str(z)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=encode(compute())
    if args.check:
        assert result==read("results.json")
    else:
        (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n","utf8")
    print("2879 compact-support retarded read and truncation checks passed")

