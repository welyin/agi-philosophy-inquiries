"""Free null current, sign memory, finite beam splitter and geometric holdouts."""
from pathlib import Path
import hashlib
import json
import math
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
spec=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
pi=math.pi


def entropy(x):
    if x<=0 or x>=1:
        return 0.
    return -x*math.log(x)-(1-x)*math.log1p(-x)


def current_hat(k):
    """Exact transform magnitude of the derivative of compact sin(pi v)^4."""
    transform=np.zeros(len(k),complex)
    for n,z in ((0,3/8),(1,-1/4),(-1,-1/4),(2,1/16),(-2,1/16)):
        u=(k+2*pi*n)
        transform+=z*np.exp(0.5j*u)*np.sinc(u/(2*pi))
    return -1j*k*transform


def spectral(spacing,max_k):
    ks=np.arange(0,max_k+spacing/2,spacing)
    sq=abs(current_hat(ks))**2
    # Endpoint contributions are zero at k=0 and negligible at the large cutoff.
    return (float(np.sum(sq*ks)*spacing/(4*pi)),
            float(np.sum(sq[1:]/ks[1:])*spacing/pi),float(np.sum(sq)*spacing/pi))


def run():
    a=spec["packet"]["amplitude"]
    # g= pi sin(2pi v) - (pi/2) sin(4pi v), for a unit-width pulse.
    norm2=5*pi*pi/8
    variance,n0,parseval=spectral(.005,420)
    coarse=spectral(.01,300)
    assert abs(parseval-norm2)<1e-9
    assert max(abs(x-y) for x,y in zip(coarse,(variance,n0,parseval)))<2e-6
    e=.5*math.erfc(a*norm2/math.sqrt(2*variance))
    energy=a*a*norm2
    m0=1.5*energy
    overlap=math.exp(-2*a*a*n0)
    tau=spec["power_transmissivity"]
    out={"input_null_energy":energy,"boost_moment":m0,"dimensionless_modular_energy":2*pi*m0,
         "matched_quadrature_mean_positive":a*norm2,"quadrature_vacuum_variance":variance,
         "input_homodyne_sign_error":e,"global_coherent_overlap":overlap,"label_results":{}}
    for p in spec["error_rates"]:
        gain=1-2*p
        compound=e+p-2*e*p
        small=(1-math.sqrt(max(0.,1-4*p*(1-p)*(1-overlap**2))))/2
        lower=math.log(2)-entropy(compound)
        upper=entropy((1-overlap)/2)-entropy(small)
        assert -1e-12<=lower<=upper+1e-10
        residual=tau*(1-gain*gain)
        beta=-math.sqrt(tau/(1-tau))*gain
        branch_data=[]
        for s,prob in ((1,1-p),(-1,p)):
            sig=math.sqrt(tau)*s+math.sqrt(1-tau)*beta
            dump=-math.sqrt(1-tau)*s+math.sqrt(tau)*beta
            assert abs(sig*sig+dump*dump-(1+beta*beta))<1e-11
            branch_data.append((prob,sig*sig,dump*dump))
        assert abs(sum(prob*sig for prob,sig,_ in branch_data)-residual)<1e-12
        out["label_results"][str(p)]={"lower_label_entropy_nats_on_early_cut":lower,
              "upper_label_entropy_nats_on_early_cut":upper,"late_cut_label_information":0.,
              "residual_null_energy_fraction":residual,"pump_input_in_signal_energy_units":beta*beta,
              "other_port_increase_mean_in_signal_units":1-residual}
    centers=np.array(spec["two_bin_centers"])
    ps=np.array(spec["two_bin_errors"])
    g=1-2*ps.mean()
    source_switch={}
    for name,errors in (("early_reliable",ps),("late_reliable",ps[::-1])):
        residual=tau*(1+g*g-2*g*(1-2*errors))
        source_switch[name]={"remaining_total_energy_fraction":float(residual.mean()),
             "remaining_focusing_fraction_relative_to_bare":float(centers@residual/centers.sum()),
             "relative_to_same_splitter_no_feedback":float(centers@residual/centers.sum()/tau)}
    assert abs(source_switch["early_reliable"]["remaining_total_energy_fraction"]-
               source_switch["late_reliable"]["remaining_total_energy_fraction"])<1e-12
    out["same_overall_tag_error_and_output_energy"]=source_switch
    return out


def canonical(a):
    if isinstance(a,dict):
        return {k:canonical(x) for k,x in a.items()}
    if isinstance(a,(float,np.floating)):
        return round(float(a),8)
    return a


data=canonical(run())
path=HERE/"results.json"
if "--check" in sys.argv:
    assert json.loads(path.read_text(encoding="utf-8"))==data
else:
    path.write_text(json.dumps(data,indent=2,sort_keys=True)+"\n",encoding="utf-8")
print("PASS",hashlib.sha256(path.read_bytes()).hexdigest()[:12])
