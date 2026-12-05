"""Two-site neutral sources and a finite inclusive-parent spectroscopy witness."""
import argparse
import hashlib
import json
from math import ceil, cos, log, pi, sin
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
M = 8
LENGTH, TICK, RADIUS = 16384, .25, .025


def physical_h(twist):
    h = np.diag(np.repeat([0., 3., 4.], M)).astype(complex)
    for x in range(M):
        for i,j,a in ((x,M+x,1.5),(M+x,2*M+x,1.),(2*M+x,M+(x+1)%M,1.)):
            phase = np.exp(1j*twist) if i>=2*M else 1.
            h[i,j] = -a*phase
            h[j,i] = np.conjugate(h[i,j])
    return h


def block(k):
    hop=abs(1+np.exp(1j*k))
    h=np.array([[0,-1.5,0],[-1.5,3,-hop],[0,-hop,4]])
    e,v=np.linalg.eigh(h)
    return e,abs(v[0])**2


def fejer(x):
    if abs(x)<1e-14:
        return 1.
    return float((sin(LENGTH*TICK*x/2)/(LENGTH*sin(TICK*x/2)))**2)


def score(e,w,center):
    return sum(w[i]*w[j]*fejer(center-(e[j]-e[i])) for i in range(3) for j in range(3))


def check_readout(twist):
    # Independent ordinary position-basis simulation, source at 0 plus at most one other site.
    h=physical_h(twist)
    e,v=np.linalg.eigh(h)
    for elapsed in (0., .5, 2.5, 5., 17.25):
        u=(v*np.exp(-1j*e*elapsed))@v.conj().T
        pp=u[:M,:M]
        def prob(d,phase):
            return float(np.sum(abs(pp[:,0]+np.exp(1j*phase)*pp[:,d])**2)/2)
        for k in (0,pi/4,-pi/4):
            recovered=float(np.sum(abs(pp[:,0])**2))
            for d in (1,2,3):
                recovered += prob(d,k*d)-prob(d,k*d+pi)
            recovered += cos(4*k)*(prob(4,0)-prob(4,pi))/2
            energies,weights=block(k+twist)
            direct=abs(np.dot(weights,np.exp(-1j*energies*elapsed)))**2
            assert abs(recovered-direct) < 2e-13


def compute():
    check_readout(0.)
    check_readout(.37)  # Non-even dispersion independently checks the signed-k reconstruction.
    e0,w0=block(0.)
    ek,wk=block(pi/4)
    groups={"rest":(e0,w0,[(0,1)]),
            "first_nonzero":(ek,wk,[(0,1),(1,2),(0,2)])}
    out={}
    recorded=[]
    for name,(e,w,pairs) in groups.items():
        lines=[]
        for i,j in pairs:
            freq=e[j]-e[i]
            val=score(e,w,freq)
            assert val>=w[i]*w[j]-1e-14
            recorded.append(val)
            lines.append({"i_j":[i+1,j+1],"center_J0_over_hbar":round(float(freq),10),
                          "positive_line_weight":round(float(w[i]*w[j]),10),
                          "parent_clock_score":round(float(val),10)})
        out[name]=lines
    tail=1/(LENGTH*sin(TICK*RADIUS/2))**2
    raw_eps=.00030
    restored_eps=8*raw_eps
    assert min(recorded)-2*restored_eps>tail
    # 15 initial settings, four clock scores from the same trials within each setting.
    n=ceil(2*log(2*60/.01)/raw_eps**2)
    return {"settings":{"sites":M, "clock_points":LENGTH,"tick_hbar_over_J0":TICK,
              "max_free_time_hbar_over_J0":(LENGTH-1)*TICK, "line_half_width_J0_over_hbar":RADIUS,
              "initial_settings_needed":15,"hypothesis_abs_signed_frequency_bound_J0_over_hbar":8},
            "finite_clock_lines":out,"largest_spurious_score_without_any_line_in_window":round(tail,10),
            "minimum_signed_stop_margin_if_raw_errors_bounded":round(min(recorded)-2*restored_eps-tail,10),
            "gap_expansion_lower_without_band_order_labels":round(float((ek[1]-ek[0])-(e0[1]-e0[0])-2*RADIUS),10),
            "per_raw_score_absolute_tolerance":raw_eps,"reconstructed_tolerance":restored_eps,
            "sufficient_independent_trials_per_setting_at_family_error_0_01":n,
            "whole_trial_count_for_15_settings":15*n}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    opt=p.parse_args()
    data=json.dumps(compute(),ensure_ascii=False,sort_keys=True,indent=2)+"\n"
    path=HERE/"independent_results.json"
    if opt.check:
        if path.read_text(encoding="utf-8")!=data:
            raise SystemExit("independent results differ")
    else:
        path.write_text(data,encoding="utf-8",newline="\n")
    print(hashlib.sha256(data.encode()).hexdigest()[:12])
