"""Directional lowest-band heat and the complete Cartan conductance tensor; all counts are integers."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
COLORS=((1,0),(-1,1),(0,-1))


def family(singlet=True):
    rows=[]
    for a,b in COLORS:
        for weak in (-1,1):
            rows.append((1,weak,a,b))
        rows.extend([(-4,0,-a,-b),(2,0,-a,-b)])
    rows.extend([(-3,-1,0,0),(-3,1,0,0)])
    if singlet:
        rows.append((6,0,0,0))
    return rows


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def bins(rows,flux):
    ans=[]
    for sign in (-1,1):
        mult=[max(sign*dot(w,flux),0) for w in rows]
        matrix=[[sum(m*w[i]*w[j] for m,w in zip(mult,rows)) for j in range(4)] for i in range(4)]
        # Conditional shot noise in a common absolute Y-voltage window; uniform partition factor.
        noise=sum(m*abs(w[0])**3 for m,w in zip(mult,rows))
        ans.append((sum(mult),matrix,noise))
    return ans


def cancelled(rows):
    linear=[sum(w[i] for w in rows) for i in range(4)]
    cubic=[sum(w[i]*w[j]*w[k] for w in rows)
           for i,j,k in itertools.combinations_with_replacement(range(4),3)]
    return not any(linear+cubic)


def partitions(weight,cubic,largest=None):
    if weight==0:
        if cubic==0:
            yield ()
        return
    ceiling = weight if largest is None else min(weight,largest)
    for n in range(1,ceiling+1):
        if n**3 > cubic:
            break
        for tail in partitions(weight-n,cubic-n**3,n):
            yield (n,)+tail


def total_reads(rows,flux):
    left,right=bins(rows,flux)
    return [left[0]+right[0],left[1][0][0]+right[1][0][0],left[2]+right[2]]


def run():
    f=family()
    reflected=[tuple(-v for v in w) for w in f]
    assert cancelled(f) and cancelled(reflected)
    for flux in itertools.product((-2,0,1),repeat=4):
        a=bins(f,flux)
        b=bins(reflected,flux)
        assert a[0][:2]==a[1][:2]==b[0][:2]==b[1][:2]
    nonsinglets=3*family(False)
    fluxes=[(t,5,8,17) for t in (-1,0,1)]
    assert all(dot(w,fluxes[0])*dot(w,fluxes[2])>0 for w in nonsinglets)
    allowed=list(partitions(18,648))
    assert set(allowed)=={(6,6,6),(8,4,4,2),(8,5,2,1,1,1)}
    out=[]
    for charges in allowed:
        rows=nonsinglets+[(n,0,0,0) for n in charges]
        assert cancelled(rows)
        reads=[total_reads(rows,flux) for flux in fluxes]
        cusp=[(reads[0][i]+reads[2][i]-2*reads[1][i])//2 for i in range(3)]
        assert cusp==[18,648,sum(n**4 for n in charges)]
        for flux in ((1,0,0,0),(1,-3,7,2),(-1,5,8,17),(0,5,8,17)):
            for reference,variant in zip(bins(f*3,flux),bins(rows,flux)):
                assert reference[:2]==variant[:2]
        out.append({"positive_singlet_charges":charges,"three_scans_total_heat_conductanceYY_noise":reads,
                    "half_cusp":cusp,"honors_registered_Z6_for_singlets":all(n%6==0 for n in charges)})
    assert [r["positive_singlet_charges"] for r in out if r["honors_registered_Z6_for_singlets"]]==[(6,6,6)]
    min_gap=min(abs(x["half_cusp"][2]-y["half_cusp"][2]) for x,y in itertools.combinations(out,2))
    return {"units":"integer mode factors, divide by calibrated conductance and partition-noise units",
            "flux_scans":fluxes,"minimum_nonsinglet_abs_flux_at_central_setting":min(abs(dot(w,fluxes[1])) for w in nonsinglets),
            "models":out,"minimum_half_cusp_noise_separation":min_gap,
            "maximum_per_setting_symmetric_noise_error_for_unique_prediction_strict":min_gap/4}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    result=run()
    body=json.dumps(result,sort_keys=True,indent=2)+"\n"
    out=HERE/"cartan_results.json"
    if args.check:
        if json.loads(out.read_text(encoding="utf-8"))!=json.loads(body):
            raise SystemExit("mixed-flux result changed")
    else:
        out.write_text(body,encoding="utf-8")
    print("2605 Cartan",hashlib.sha256(body.encode()).hexdigest()[:12])
