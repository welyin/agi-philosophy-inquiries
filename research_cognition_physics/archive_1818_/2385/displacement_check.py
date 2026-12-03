"""Recompute a bounds-only use of Cleland et al., Nat. Commun. 15, 4979."""
from math import exp, sqrt
from pathlib import Path
import hashlib
import json
import sys

import numpy as np


def rounded(x):
    return float(f"{x:.10g}")


def interval(low,high):
    return [rounded(low),rounded(high)]


def recompute():
    n0=2.29
    after_second_0=6.97
    after_second_5=3.06
    wait=5.0
    t2=2.2
    dt2=.2
    low_r2=(after_second_0-n0)/3
    high_r2=n0
    qmin=exp(-wait/(t2-dt2))
    qmax=exp(-wait/(t2+dt2))
    w_min=low_r2*qmin*qmin
    w_max=high_r2*qmax*qmax
    residual=after_second_5-high_r2*(1+qmax)**2
    n_before_min=after_second_5-high_r2*(1+2*qmax)
    n_before_max=after_second_5-low_r2*(1-2*qmax)
    half_lower=after_second_5-high_r2*(.75+qmax)
    half_upper=after_second_5-low_r2*(.75-qmax)
    gap=6.62607015e-34*2.339e9
    assert np.isclose(low_r2,1.56)
    assert residual>0 and w_min>0
    for r2 in np.linspace(low_r2,high_r2,9):
        for q in np.linspace(qmin,qmax,7):
            for cosine in np.linspace(-1,1,21):
                n=after_second_5-r2-2*r2*q*cosine
                w=r2*q*q
                half=n+r2/4+r2*q*cosine
                assert n_before_min-1e-12<=n<=n_before_max+1e-12
                assert n-w>=residual-1e-12
                assert half_lower-1e-12<=half<=half_upper+1e-12
                assert np.isclose(half,(n+after_second_5)/2-r2/4)
    # Equal bare number spectra and equal mean after every displacement;
    # unrestricted cyclic-unitary work is different.
    psi=np.array([1.,0.,1.])/sqrt(2)
    coherent=np.outer(psi,psi)
    dephased=np.diag(np.diag(coherent))
    b=np.diag(np.sqrt([1.,2.]),1)
    energies=np.arange(3)
    arbitrary=[]
    for state in [coherent,dephased]:
        n=np.trace(state@(b.T@b)).real
        mean=np.trace(state@b)
        assert np.isclose(n,1) and np.isclose(mean,0)
        arbitrary.append(n-energies@np.linalg.eigvalsh(state)[::-1])
    assert np.allclose(arbitrary,[1,.5])
    return {
        "publication":"Cleland, Wollack, Safavi-Naeini, doi:10.1038/s41467-024-48306-0, Fig.3d-f and Eq.(5)",
        "mechanical_frequency_Hz":2339000000,"J_per_phonon":rounded(gap),
        "same_trace_printed_central_values":{"after_first":n0,"after_second_at_0us":after_second_0,
                                            "after_second_at_5us":after_second_5,"amplitude_T2_us":t2,
                                            "reported_fit_error_us":dt2},
        "conditions":"centered preparation, same ideal displacement amplitude twice, reported exponential fit, bounded readout tails",
        "squared_pulse_radius_phonons":interval(low_r2,high_r2),
        "displacement_work_fraction_of_own_initial_value_at_5us":interval(qmin*qmin,qmax*qmax),
        "pre_second_5us_optimal_displacement_work_phonons":interval(w_min,w_max),
        "pre_second_5us_optimal_displacement_work_J":interval(w_min*gap,w_max*gap),
        "pre_second_5us_mean_phonons":interval(n_before_min,n_before_max),
        "unremovable_by_any_displacement_min_phonons_at_5us":rounded(residual),
        "min_phonons_ADDED_by_the_full_analysis_pulse_at_5us":rounded(low_r2*(1-2*qmax)),
        "prospective_half_amplitude_same_5us_phase_mean_phonons":interval(half_lower,half_upper),
        "limits":"printed means taken at central values; lifetime interval is sensitivity, not a joint confidence interval",
        "equal_histogram_and_displaced_means_general_unitary_work_example_phonons":[1,.5]
    }


if __name__=="__main__":
    data=(json.dumps(recompute(),indent=2)+"\n").encode()
    path=Path(__file__).with_name("displacement_results.json")
    if sys.argv[1:]==["--check"]:
        assert data==path.read_bytes()
    elif not sys.argv[1:]:
        with path.open("xb") as f:
            f.write(data)
    else:
        raise SystemExit("Usage: displacement_check.py [--check]")
    print(hashlib.sha256(data).hexdigest()[:12])
