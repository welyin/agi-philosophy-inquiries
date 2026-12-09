"""Four calibrated transmon bonds: a bounded one-photon trace and a two-photon holdout."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def single_matrix(params, flux):
    h = np.zeros((4,4))
    for (i,j),v in zip(params["edge_order"],params[flux+"_edge_abs_MHz"]):
        h[i,j] = h[j,i] = -v if flux=="pi" and (i,j)==(3,2) else v
    return h


def two_matrix(h, U):
    # +/- common 01 frequency adds the same phase to every two-photon state.
    # Set 2*w_i+U_i to zero on each site to reproduce the 02 resonance.
    w = -U/2
    states = [tuple(int(i==a)+int(i==b) for i in range(4)) for a in range(4) for b in range(a,4)]
    H = np.zeros((len(states),len(states)))
    for col,n in enumerate(states):
        H[col,col] = np.dot(w,n)+sum(U[i]*x*(x-1)/2 for i,x in enumerate(n))
        for a in range(4):
            for b in range(4):
                if n[b] and h[a,b]:
                    out=list(n)
                    out[b]-=1
                    out[a]+=1
                    H[states.index(tuple(out)),col] += h[a,b]*math.sqrt(n[b]*(n[a]+1))
    assert np.allclose(H,H.T)
    return H,states.index((2,0,0,0)),states.index((0,0,0,2))


def transfer_curve(H, left, right, times):
    e,v=np.linalg.eigh(H)
    amps = np.exp(-2j*math.pi*np.outer(times,e)) @ (v[right,:]*v[left,:].conjugate())
    return abs(amps)**2


def first_pair_window(h,U):
    mean=np.sum(np.abs(h))/8
    assert mean>0
    tau=np.mean(abs(U))/(8*mean**2)
    H,source,sink=two_matrix(h,U)
    grid=tau*np.linspace(.65,1.35,14001)
    probs=transfer_curve(H,source,sink,grid)
    imax=np.argmax(probs)
    assert 0<imax<len(grid)-1
    return {"leading_first_arrival_us":round(float(tau),9),
            "exact_probability_at_leading_arrival":round(float(transfer_curve(H,source,sink,[tau])[0]),8),
            "largest_in_declared_first_lobe_window_us":round(float(grid[imax]),8),
            "probability_at_lobe_maximum":round(float(probs[imax]),8)}


def solve(c):
    h=single_matrix(c,"pi")
    time=9/(4*c["pi_mean_J_over_2pi_in_article_MHz"])
    m=h[np.ix_([0,3],[1,2])]
    sq=m @ m.T
    vals=np.linalg.eigvalsh(sq)
    low,high=np.sqrt(vals)
    envelope=2*abs(sq[0,1])/(vals[1]-vals[0])*math.sin(math.pi*(high-low)*time)
    assert math.pi*(high-low)*time<math.pi/2
    dd=2*math.pi*time*2*c["edge_fit_width_MHz"]
    measured=transfer_curve(h,0,3,np.linspace(0,time,20001))
    assert max(measured) <= envelope**2 and (envelope+dd)**2 < c["published_single_readout"]["right_site_fraction_less_than"]
    clean=np.sign(h)*c["pi_mean_J_over_2pi_in_article_MHz"]
    assert max(transfer_curve(clean,0,3,np.linspace(0,time,101)))<1e-24
    rows={}
    for flux in ("pi","zero"):
        H=single_matrix(c,flux)
        U=-np.asarray(c[flux+"_EC_MHz"])
        rows[flux]= first_pair_window(H,U)
    # Without interactions the amplitude for two indistinguishable L photons
    # to both end at R equals the square of the one-body amplitude.
    free,i,f=two_matrix(h,np.zeros(4))
    ts=np.linspace(0,time,233)
    assert np.allclose(transfer_curve(free,i,f,ts),transfer_curve(h,0,3,ts)**2,atol=1e-13)
    return {"pi_single": {"comparison_window_us":round(time,9),
                "two_positive_singular_frequencies_MHz":[round(float(low),8),round(float(high),8)],
                "max_probability_grid":round(float(max(measured)),8),
                "analytic_probability_ceiling":round(float(envelope**2),8),
                "ceiling_allowing_four_one_fit_widths":round(float((envelope+dd)**2),8),
                "pair_both_right_no_interaction_ceiling_nominal":round(float(envelope**4),9)},
            "doublon_conditional_closed_dynamics":rows}


def audit_file(path, meta, target):
    # Optional independent replay when the original Dryad file is available.
    desc = meta[path.name]
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if digest!=desc["sha256"]:
        raise ValueError(f"Unexpected SHA-256 for {path.name}")
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader=csv.DictReader(f)
        names={k.strip().lower():k for k in reader.fieldnames}
        tk=names["time (us)"]
        pk=names["qubit 4 pif exp"]
        points=sorted((float(row[tk]),float(row[pk])) for row in reader if row[tk].strip() and row[pk].strip())
    if path.name.startswith("Figure2"):
        end=target["pi_single"]["comparison_window_us"]
        sample=[p for p in points if 0<=p[0]<=end]
        return {"in_nine_swaps_peak_time_and_P":max(sample,key=lambda p:p[1]),"rows":len(sample)}
    tau=target["doublon_conditional_closed_dynamics"]["pi"]["leading_first_arrival_us"]
    sample=[p for p in points if .65*tau<=p[0]<=1.35*tau]
    return {"closest_time_and_P":min(points,key=lambda p:abs(p[0]-tau)),
            "first_lobe_empirical_max_time_and_P":max(sample,key=lambda p:p[1]),"rows":len(sample)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--observations",nargs="+",type=Path)
    args=parser.parse_args()
    inp=json.loads((HERE/"inputs.json").read_bytes())
    result=solve(inp)
    if args.observations:
        print(json.dumps({f.name:audit_file(f,inp["dryad_public_file_metadata"],result) for f in args.observations},indent=2))
    elif args.check:
        assert result==json.loads((HERE/"results.json").read_bytes())
        print("3177 OK: four measured links, analytic leakage ceiling, exact two-photon holdout, free-boson control")
    else:
        (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
