"""Doubles of the projective UCCSD ground-state generator, in the layouts of the Faddeev channel builders.

The generator sigma = T - T^dagger of Psi_0 = exp(sigma) Phi_0 is the projective UCCSD of IPUCC.solve_ground, every
transformed operator truncated after `bch` nested commutators. Its doubles theta_ij^ab are the common amplitudes of
every Faddeev pair channel (SingleReference.ADC.pair_channel_amplitudes); its singles are returned but enter no
channel.

    from pyscf import gto, scf
    from src.CodeGeneration.ucc.generate import GenerateUCC
    from src.SingleReference.CC.ucc.cache import UCCSpec
    from src.SingleReference.CC.ucc.ground_doubles import ucc_doubles
    from src.SingleReference.ADC.pair_channel_amplitudes import restricted_channel_amplitudes
    GenerateUCC(UCCSpec(rank=2, bch=2, kmax=2, spin='restricted'))
    mf = scf.RHF(gto.M(atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692', basis='6-31g')).run()
    theta, e_tot, t1 = ucc_doubles(mf, bch=2, frozen_core=1)
    channels = restricted_channel_amplitudes(theta, 'bogoliubov')

Restricted spin: theta[i, j, a, b] with i, a alpha and j, b beta (the pyscf t2 layout), made exactly closed shell
(t_ij^ab = t_ji^ba, as the Dyson form takes it). Spin orbitals: the antisymmetric theta[i, j, a, b] over
[occ_a, occ_b] and [vir_a, vir_b]. Exact four-index integrals only: a density-fitted reference is refused.
"""
from src.SingleReference.CC.ucc.dyson import closed_shell
from src.SingleReference.CC.ucc.ucc import IPUCC

SPINS = ('restricted', 'so')


def ucc_doubles(mf, bch=2, spin='restricted', frozen_core=0, numerics=None):
    """(theta[i, j, a, b], total UCCSD energy, t1[i, a]) of the projective UCCSD ground state of a closed-shell RHF
    reference with `bch` nested commutators (module docstring for the layouts). The ground state of the ion
    equations of 1h + 2h1p is used: it does not depend on the ion classes."""
    if spin not in SPINS:
        raise ValueError(f'spin={spin!r}: one of {SPINS}')
    if getattr(mf, 'with_df', None) is not None:
        raise ValueError('a density-fitted reference: the UCC equations have no density-fitted integral option (the '
                         'generator writes them on exact four-index integrals only); pass the RHF without '
                         'density_fit()')
    ucc = IPUCC(mf, rank=2, bch=bch, kmax=2, spin=spin, frozen_core=frozen_core, numerics=numerics)
    e_tot = ucc.solve_ground()
    t = ucc.ground['t']
    if spin == 'so':
        t1, t2 = t                                   # t1[a, i], t2[a, b, i, j]
        return t2.transpose(2, 3, 0, 1).copy(), e_tot, t1.T.copy()
    t = {(n, p): x for (n, p, _), x in zip(ucc.amp_blocks, closed_shell(t, ucc.amp_blocks))}
    return t[(2, 'abab')].transpose(2, 3, 0, 1).copy(), e_tot, t[(1, 'aa')].T.copy()
