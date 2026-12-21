"""Satellite states of the water cation by symmetry and configuration: the labelled 2h1p satellites of IP-UCCSD
(1h + 2h1p, two commutators), and the same labels on Dyson-UCCSD with 2h1p + 2p1h satellites, whose cation roots are
interior eigenvalues found by the harmonic Davidson. A label names the state by its dominant configuration class
(here the pairs of occupied shells counted from the top), its degeneracy, whether it couples to 1h, its irreps and
its rank among the matching states."""
import os
import sys

from pyscf import gto, scf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.CodeGeneration.ucc.generate import GenerateUCC
from src.SingleReference.CC.ucc.cache import UCCSpec
from src.SingleReference.CC.ucc.dyson import DysonUCC
from src.SingleReference.CC.ucc.satellites import SatelliteSearch

GenerateUCC(UCCSpec(rank=2, bch=2, kmax=2, spin='restricted'),
            UCCSpec(rank=2, bch=2, kmax=2, spin='restricted', dyson=True), log=None)

mol = gto.M(atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692', basis='6-31g', verbose=0,
            symmetry=True)
mf = scf.RHF(mol).run()
labels = [
    dict(label='2 2B1 (3a1)-1(1b1)-1(4a1)1', cls=['nd:1', 'nd:2'], d=1, one_h=True, irreps=['@nd:1'], n=1),
    dict(label='2 2A1 (1b1)-2(4a1)1', cls=['nd:1', 'nd:1'], d=1, one_h=True, irreps=['A'], n=1),
]
search = SatelliteSearch(mf, labels, frozen_core=1)
record = search.solve(DysonUCC(mf, rank=2, bch=2, kmax=2, frozen_core=1))
for label, ref, dyson in zip(labels, search.reference_satellites(), record['satellites']):
    print(f"{label['label']:30s}  IP-UCCSD {ref['ip_eV']:7.3f} eV   Dyson-UCCSD {dyson['ip_eV']:7.3f} eV   "
          f"1h weight {dyson['w1h']:.1e}")
