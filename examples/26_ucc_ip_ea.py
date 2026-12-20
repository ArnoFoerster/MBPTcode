"""Ionization potentials and electron affinities of water by unitary coupled cluster

UCCSD with the two-commutator (quadratic) transform, three ways:

    1. IP-UCCSD on 1h + 2h1p (kmax=2), and on 1h + 2h1p + 3h2p (kmax=3);
    2. Dyson-UCCSD, which treats the N-1 and N+1 sectors in one matrix
       (2h1p + 2p1h satellites), giving the IP and the EA together with
       their pole strengths;
    3. pyscf's EOM-IP-CCSD and EOM-EA-CCSD on the same reference, for
       comparison.

The generated UCC equations are written to a cache the first time
(GenerateUCC); later runs read them back.
"""
import os
import sys

from pyscf import cc, gto, scf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.CodeGeneration.ucc.generate import GenerateUCC
from src.SingleReference.CC.ucc.cache import UCCSpec
from src.SingleReference.CC.ucc.dyson import DysonUCC
from src.SingleReference.CC.ucc.ucc import IPUCC

HARTREE_EV = 27.211386245988

GenerateUCC(UCCSpec(rank=2, bch=2, kmax=2, spin='restricted'),
            UCCSpec(rank=2, bch=2, kmax=3, spin='restricted'),
            UCCSpec(rank=2, bch=2, kmax=2, spin='restricted', dyson=True), log=None)

mol = gto.M(atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692', basis='6-31g', verbose=0)
mf = scf.RHF(mol).run()

# 1. IP-UCCSD: the first IP (hole in 1b1, the highest occupied orbital)
for kmax in (2, 3):
    ucc = IPUCC(mf, rank=2, bch=2, kmax=kmax, spin='restricted', frozen_core=1)
    ucc.solve_ground()
    ip, _, w1h = ucc.principal_ip(ucc.homo())
    print(f'IP-UCCSD   kmax={kmax}   IP = {ip * HARTREE_EV:7.3f} eV   1h weight {w1h:.3f}')

# 2. Dyson-UCCSD: IP and EA from one matrix (active indices: occupied first, then virtual)
dyson = DysonUCC(mf, rank=2, bch=2, kmax=2, frozen_core=1)
dyson.solve_ground()
homo, lumo = dyson.ham.no - 1, dyson.ham.no
ip, z_ip = dyson.ip(homo)
ea, z_ea = dyson.ea(lumo)
print(f'Dyson-UCCSD          IP = {ip * HARTREE_EV:7.3f} eV   pole strength {z_ip:.3f}')
print(f'Dyson-UCCSD          EA = {ea * HARTREE_EV:7.3f} eV   pole strength {z_ea:.3f}')

# 3. pyscf EOM-CCSD on the same reference and frozen core
ccsd = cc.CCSD(mf, frozen=1).run()
print(f'EOM-IP-CCSD (pyscf)  IP = {ccsd.ipccsd(nroots=1)[0] * HARTREE_EV:7.3f} eV')
print(f'EOM-EA-CCSD (pyscf)  EA = {ccsd.eaccsd(nroots=1)[0] * -HARTREE_EV:7.3f} eV')
