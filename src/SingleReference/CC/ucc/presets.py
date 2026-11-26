"""Named members of the IP-UCC ladder. Each is a solver whose solve_ground() returns the total energy, homo() the
hole of the first IP and principal_ip(hole) the tuple (IP in Hartree, eigenvector of its cation matrix, 1h weight).

    'qucc'   UCCSD with the quadratic (two-commutator) transform, IPUCC(rank=2, bch=2): IPs exact through third order
    'ucc2'   IP-UCC2 (ucc2.py): singles as an orbital rotation, first-order doubles, 1h + 2h1p; exact through second
             order

kmax and spin apply to 'qucc' (kmax 2: 1h + 2h1p, 3: + 3h2p); 'ucc2' is defined on 1h + 2h1p and restricted only.

    from pyscf import gto, scf
    from src.CodeGeneration.ucc.generate import GenerateUCC
    from src.SingleReference.CC.ucc.cache import UCCSpec
    from src.SingleReference.CC.ucc.presets import ip_ucc_preset
    GenerateUCC(UCCSpec(rank=2, bch=2, kmax=2, spin='restricted'))
    mf = scf.RHF(gto.M(atom='Ne', basis='6-31g')).run()
    solver = ip_ucc_preset(mf, 'qucc', frozen_core=1)
    solver.solve_ground()
    ip = solver.principal_ip(solver.homo())[0]
"""
from src.SingleReference.CC.ucc.ucc import IPUCC
from src.SingleReference.CC.ucc.ucc2 import IPUCC2

PRESETS = ('qucc', 'ucc2')


def ip_ucc_preset(mf, method, kmax=2, spin='restricted', frozen_core=0, numerics=None):
    """The solver of a named IP-UCC method (module docstring) on a closed-shell RHF reference."""
    if method not in PRESETS:
        raise ValueError(f'method={method!r}: one of {PRESETS}')
    if method == 'ucc2':
        if kmax != 2:
            raise ValueError(f'kmax={kmax!r}: IP-UCC2 is defined on 1h + 2h1p (kmax=2)')
        if spin != 'restricted':
            raise ValueError(f"spin={spin!r}: IP-UCC2 works in the spatial orbitals of the reference ('restricted')")
        return IPUCC2(mf, frozen_core=frozen_core, numerics=numerics)
    return IPUCC(mf, rank=2, bch=2, kmax=kmax, spin=spin, frozen_core=frozen_core, numerics=numerics)
