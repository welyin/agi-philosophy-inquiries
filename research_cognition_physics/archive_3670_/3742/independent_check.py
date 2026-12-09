"""Composition null direction and two independent spectroscopy contrasts in silicon."""
import argparse
import itertools
import json
import math
import runpy
from pathlib import Path

HERE=Path(__file__).resolve().parent

def read(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))

def run():
    v=read("independent_inputs.json")
    masses=v["mass_u"]
    p=v["natural_representative"]
    m0, m1, m2=masses
    avg=sum(pj*m for pj,m in zip(p,masses))
    w=m2-m0
    def at_fraction(p1):
        p2=(avg-m0-p1*(m1-m0))/w
        out=[1-p1-p2,p1,p2]
        assert abs(sum(x*m for x,m in zip(out,masses))-avg)<1e-12
        var=sum(x*(m-avg)**2 for x,m in zip(out,masses))
        inferred=((avg-m0)*(m2-avg)-var)/((m1-m0)*(m2-m1))
        assert abs(inferred-p1)<1e-13
        return {"fractions":out,"variance_u2":var,"g2":var/avg**2}
    none,nat,high=[at_fraction(x) for x in (0,p[1],(avg-m0)/(m1-m0))]
    delta_g=none["g2"]-nat["g2"]
    def structure(labels,phase_steps):
        weights=[masses[i] for i in labels]
        # At either nonzero discrete harmonic, all constant mass terms cancel.
        roots=(1,1j,-1,-1j)
        return abs(sum((m-m0)*roots[(phase_steps*j)%4] for j,m in enumerate(weights)))**2/len(weights)
    ordered=[0,2,0,2]
    domains=[0,0,2,2]
    g= v["regions"]
    def mix(x):
        return m2-x*w
    xs=g["fraction28"]
    obs=g["raman_wavenumber_cm_inverse"]
    dx=g["fraction_marginal_error"]
    rows={}
    for i in (0,2):
        ratios=[math.sqrt(mix(xs[1]+u)/mix(xs[i]+d)) for u,d in itertools.product((-dx,dx),repeat=2)]
        centers=[obs[1]*q for q in ratios]
        # If the true anchor and target centers can both move by eps, the residual
        # can shrink by eps*(1+q) for each fixed admissible isotope ratio.
        eps=max(0,min((abs(obs[1]*q-obs[i])/(1+q) for q in ratios)))
        if min(centers)<=obs[i]<=max(centers):
            eps=0
        predicted=obs[1]*math.sqrt(mix(xs[1])/mix(xs[i]))
        rows[g["labels"][i]]={"physical_prediction":predicted,"measured":obs[i],"residual":obs[i]-predicted,
              "APT_box_only":[min(centers),max(centers)],"minimum_equal_Raman_center_halfwidth_for_consistency":eps}
    b=v["bulk"]
    mixbulk=b["wavenumber_29"]*math.sqrt(m1/mix(b["fraction28_approx"]))
    inferbulk=(m2-m1*(b["wavenumber_29"]/b["wavenumber_mixed"])**2)/w
    x=v["spin"]
    f0=x["base_gamma_MHz_per_T"]*x["field_T"]
    widths=v["widths_cm_inverse"]
    formal_width=sum(widths[j] for j in ("anharmonic","isotope","surface"))
    n95={str(eta):math.ceil(math.log(.05)/math.log1p(-eta*p[1])) for eta in (1,.5)}
    return {"same_mean":{"mean_u":avg,"spinless":none,"natural":nat,"highest_29":high,
           "separation_in_g2_spinless_vs_natural":delta_g,"half_gap_in_g2_for_equal_symmetric_predictions":delta_g/2,
           "independent_sites_for_095_at_least_one_true_29_detected":n95},
        "same_two_mass_moments":{"S_pi_ordered":structure(ordered,2),"S_pi_domains":structure(domains,2),
                           "S_halfpi_ordered":structure(ordered,1),"S_halfpi_domains":structure(domains,1)},
        "wire_heldout_wavenumber_cm_inverse":rows,
        "bulk":{"mass_only_wavenumber":mixbulk,"observed":b["wavenumber_mixed"],"28_fraction_needed":inferbulk},
        "wire_linewidth":{"model_sum_cm_inverse":formal_width,"measured":widths["mixed_wire"],
                          "residual_cm_inverse":widths["mixed_wire"]-formal_width},
        "nuclear_freq_MHz":{"ionized_from_other_spin_field_and_bulk_gamma":f0,
                            "neutral_from_field_and_rough_ESR_split":f0+x["rough_ESR_splitting_MHz"]/2,
                            "ionized_residual":x["actual_ionized_MHz"]-f0,
                            "neutral_residual":x["actual_neutral_MHz"]-(f0+x["rough_ESR_splitting_MHz"]/2)}}

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    res=run()
    if parser.parse_args().check:
        compare=runpy.run_path(str(HERE.parent/"3728"/"check.py"))["compare"]
        compare(res,read("independent_results.json"))
        print("PASS 3742 three-isotope null, Raman spatial holdouts and independent spin readout")
    else:
        print(json.dumps(res,indent=2))
