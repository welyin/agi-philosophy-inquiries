"""Two real HH settings predict an HL recoil strength, not a qubit-loading probability."""
import argparse
import hashlib
import json
from math import isclose, pi, sqrt
from pathlib import Path


HERE = Path(__file__).resolve().parent


def combine(a,b,sign):
    return tuple(x+sign*y for x,y in zip(a,b))


def mass2(q):
    return q[0]*q[0]-sum(x*x for x in q[1:])


def leg(m,y,z):
    return (sqrt(m*m+y*y+z*z),0.,y,z)


def scattering(m,M,p,pair,orientation=1):
    z=sqrt(3)
    # Four vectors in E,x,y,z order for an exclusive matrix element.
    if pair:
        a,b=leg(M,p,0),leg(M,-p,0)
        c,d=leg(m,orientation*p,z),leg(m,-orientation*p,-z)
        exchange=(combine(a,c,-1),combine(a,d,-1))
    else:
        a,b=leg(M,0,0),leg(m,orientation*p,z)
        c,d=leg(M,orientation*p,0),leg(m,0,z)
        exchange=(combine(a,b,1),combine(a,d,-1))
    assert max(abs(x-y) for x,y in zip(combine(a,b,1),combine(c,d,1)))<1e-13
    den=[mass2(q)-m*m for q in exchange]
    return -M*M*sum(1/x for x in den),den


def partner_checks():
    # On an actual mirror-coherent elastic receipt, c denotes H_s,B_-s jointly.
    # Initial maximally entangled old partner r with X, independent of c.
    signs=(-1,1)
    after={(s,s,c):.5 for s in signs for c in signs}
    def bell_weight(state):
        return sum(abs(sum(state.get((r,x,r),0) for r in signs)/sqrt(2))**2
                   for x in signs)
    matched={(r,1,c): amp for (r,x,c),amp in after.items() if x==c}
    match=sum(abs(x)**2 for x in matched.values())
    return {"partner_Bell_if_X_not_coupled_given_elastic_receipt":bell_weight(after),
            "extra_local_match_and_erase_given_elastic_receipt":match,
            "partner_Bell_and_extra_match_given_elastic_receipt":bell_weight(matched),
            "partner_Bell_given_elastic_receipt_and_match":bell_weight(matched)/match,
            "A_was_the_supplier_if_equal_A_B_exposures_given_either_selected_transfer":.5}


def rounded(x):
    if isinstance(x,float):
        return float(format(x,".12g"))
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(v) for v in x]
    return x


def compute():
    m=1/1.00811342523
    M=sqrt(m*m+3)
    source=json.loads((HERE.parent/"2151"/"results.json").read_text(encoding="utf-8"))
    assert abs(M-source["central_add_mass"])<1e-12
    kappa=.25
    g=kappa*kappa/(M*M)
    def coefficients(light):
        heavy=sqrt(light*light+3)
        return [scattering(light,heavy,2,True)[0],
                scattering(light,heavy,1,True)[0],
                scattering(light,heavy,2,False)[0]]
    c2,c1,cL=coefficients(m)
    assert isclose(cL,2*sqrt(M*M+4)/(M+2*sqrt(M*M+4)))
    assert all(isclose(scattering(m,M,p,kind,1)[0],scattering(m,M,p,kind,-1)[0])
               for p,kind in [(1,True),(2,True),(2,False)])
    w=(cL-c1)/(c2-c1)
    d=(cL-c2)*(cL-c1)
    incident = {}
    for name,contact in [("pure_cubic",0),("load_cancelled",cL),
                         ("pair2_sign_flipped",2*c2),("common_complex_check",.7+.3j)]:
        two,one,elastic=[abs(c-contact)**2 for c in (c2,c1,cL)]
        predicted=w*two+(1-w)*one+d
        assert abs(predicted-elastic)<1e-14
        incident[name]={"I_HH_2_over_g_squared":two,"I_HH_1_over_g_squared":one,
                        "heldout_I_HL_over_g_squared":elastic}
    # The final L laboratory energy bounds u in the recoil setup at fixed entrance.
    E=sqrt(M*M+4)
    def c(e):
        return M/(2*e-M)-M/(M+2*E)
    err_energy=.01
    shape_range=[c(M+err_energy),c(M-err_energy)]
    assert shape_range[0]<cL<shape_range[1]
    return rounded({
        "m":m,"M":M,"kappa":kappa,"g":g,
        "weak_pole_width_LL":g*sqrt(M*M/4-m*m)/(16*pi),
        "pair_production_c2_c1_and_recoil_cL":[c2,c1,cL],
        "HL_propagator_denominators":scattering(m,M,2,False)[1],
        "HL_pure_cubic_amplitude":g*cL,
        "HL_pure_cubic_squared_amplitude":(g*cL)**2,
        "training_pair2_weight":w,"training_pair1_weight":1-w,
        "added_g_squared_weight":d,"error_factor_for_equal_pair_intensity_errors":abs(w)+abs(1-w),
        "example_pair_error_0.02_and_squared_g_error_0.04_bound_in_nominal_g_squared":
            (abs(w)+abs(1-w))*.02+d*.04,
        "training_and_holdout":incident,
        "recoil_cL_if_final_L_lab_energy_M_plusminus_0.01":shape_range,
        "old_mass_endpoints_c2_c1_cL":[coefficients(v) for v in source["mass_light"]],
        "conditional_quantum_tests":partner_checks()
    })


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=json.dumps(compute(),ensure_ascii=False,indent=2,sort_keys=True)+"\n"
    target=HERE/"independent_results.json"
    if args.check:
        if target.read_text(encoding="utf-8")!=data:
            raise SystemExit("independent results differ")
    else:
        target.write_text(data,encoding="utf-8",newline="\n")
    print(hashlib.sha256(data.encode()).hexdigest()[:12])
