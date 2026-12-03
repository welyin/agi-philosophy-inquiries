"""Independent isotope subtraction. Source numbers are transcribed in the review."""
import argparse
from decimal import Decimal as D, localcontext
import hashlib
from itertools import product
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def calculate():
    # Direct atomic masses (u), direct conditional H2+/D+ cyclotron ratio.
    data = [("3.021378241561","0.000000000061"),("2.013553212535","0.000000000017"),
            ("1.007276466598","0.000000000033"),("0.9992316600030","0.0000000000043")]
    centers=[D(c) for c,_ in data]
    errors=[D(e) for _,e in data]
    uev=D('931494102.42')  # fixed 2018 conversion, eV
    hc=D('6.62607015e-34')*D(299792458)/D('1.602176634e-19')*100
    theory=(D('131224.6841650')-D('131058.1219937'))*hc
    def contrast(hd,d,p,ratio):
        return ((d-p)+(d/ratio-hd))*uev
    bounds=[contrast(*(v+sg*e for v,sg,e in zip(centers,signs,errors)))
            for signs in product([-1,1],repeat=4)]
    value=contrast(*centers)
    deriv=[-uev,(1+1/centers[3])*uev,-uev,-centers[1]*uev/centers[3]**2]
    rss=sum((x*y)**2 for x,y in zip(deriv,errors)).sqrt()
    r0=centers[1]/(centers[0]-centers[1]+centers[2])
    r_qed=centers[1]/(centers[0]-centers[1]+centers[2]+theory/uev)
    assert min(bounds)<0<theory<max(bounds)
    return {k:format(v,'.12f') for k,v in dict(
        isotope_binding_contrast_eV=value, one_width_box_low_eV=min(bounds),
        one_width_box_high_eV=max(bounds), independent_errors_illustration_eV=rss,
        QED_contrast_eV=theory, R_from_no_isotope_effect=r0, R_from_QED=r_qed,
        relative_ratio_target_ppt=(r0-r_qed)/r0*D('1e12'),
        HD_mass_halfwidth_alone_eV=errors[0]*uev).items()}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    with localcontext() as ctx:
        ctx.prec=45
        data=json.dumps(calculate(),indent=2)
    path=HERE/'independent_results.json'
    if parser.parse_args().check:
        assert json.loads(path.read_bytes())==json.loads(data)
    else:
        path.write_text(data+'\n',encoding='utf8')
    print(hashlib.sha256(data.encode()).hexdigest()[:12])
