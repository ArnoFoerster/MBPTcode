"""The pair operators of `LinearResponse.pair_response` on an unrestricted
reference: the mean field's own response and the spin-conserving BSE's, on one
vector of the alpha pairs, then the beta ones. A pair stands for one electron."""
import numpy as np

from src.Base.pyscf.pyscf_interface import noccs_of
from src.SingleReference.BSE.unrestricted import (
    PairSpace, UnrestrictedBlockAction, pair_diagonal)
from src.SingleReference.LinearResponse.pair_response import (MeanFieldPairs,
                                                              PairOperator)


class UnrestrictedMeanFieldPairs(PairOperator):
    """`MeanFieldPairs` of an unrestricted mean field, on (n, npair)
    amplitudes, the alpha pairs before the beta ones."""

    def __init__(self, mf):
        self.space = PairSpace('conserving', noccs_of(mf),
                               np.shape(mf.mo_coeff)[-1])
        self.gaps = pair_diagonal(self.space, mf.mo_energy)
        self.orbitals = [(np.asarray(C)[:, :n], np.asarray(C)[:, n:])
                         for C, n in zip(mf.mo_coeff, noccs_of(mf))]
        self.real = mf.gen_response(hermi=1)
        self.imaginary = mf.gen_response(hermi=2)

    def _response(self, z, kernel, sign):
        half = np.array([
            np.einsum('ma,nia,ri->nmr', vir, x, occ, optimize=True)
            for x, (occ, vir) in zip(self.space.split(z), self.orbitals)])
        d = half + sign * half.transpose(0, 1, 3, 2)
        v = np.asarray(kernel(d)).reshape(d.shape)
        return self.gaps * z + self.flat([
            np.einsum('ma,nmr,ri->nia', vir, v_s, occ, optimize=True)
            for v_s, (occ, vir) in zip(v, self.orbitals)])

    @staticmethod
    def flat(blocks):
        """(n, npair) of the two spins' (n, nocc, nvir)."""
        return np.concatenate([b.reshape(len(b), -1) for b in blocks], axis=1)

    sum_and_difference = MeanFieldPairs.sum_and_difference


def unrestricted_bse_pair_operator(eps, noccs, B, W_aux):
    """`bse_pair_operator` of an unrestricted reference on (n, npair)
    amplitudes: eps (2, nmo), B the two spins' (naux, nmo, nmo) factors and
    W_aux the one screened interaction of both, None the bare exchange."""
    space = PairSpace('conserving', noccs, np.shape(B[0])[-1])
    action = UnrestrictedBlockAction(space, eps, B, W_aux, noccs)
    return PairOperator(action, action.d)
