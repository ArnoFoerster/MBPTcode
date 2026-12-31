"""The exact exchange a mean field's analytic Hessian takes beside pyscf's own.

A reference's exchange is a sum of channels, K_ref = sum_w c_w K(w), over the
bare (w = 0) and the long-range (erf(w r)/r) Coulomb operator
(`pyscf_interface.exchange_channels`). pyscf's Hessian differentiates it for
exact integrals, and the bare channel for a density fit. Two cases are taken
here:

  * an ISDF-K mean field: every channel, on its interpolation
    (`isdf_second_derivative.InterpolatedExchange`);
  * the long-range channel of a density-fitted mean field, on four-centre
    integrals (`FourCentreExchange`), the integrals its force's skeleton
    takes for that channel
    (`mean_field_response.exchange_channel_skeleton`). The attenuated metric
    of an auxiliary basis is rank deficient, and the derivative of a
    truncated inverse is not that of the inverse.

Both operators answer, at unit weight per channel they carry,

    matrix(v, X)              K^v[X] along a nuclear direction v,
    fixed_second(A, B)        the part of Tr[A K^xy[B]] formed once for all
                              directions,
    columns(v, held, pairs)   the rest of it along v for held = (A, B), plus
                              Tr[A K^x[B]] over the pairs, for every x.
"""
import copy
import weakref

import numpy as np
from pyscf.hessian import rhf as rhf_hessian

from src.Base.factorization.isdf_jk import exchange_realization
from src.Base.pyscf.pyscf_interface import exchange_channels
from src.gradients.isdf_mean_field import (exchange_free_reference,
                                           full_range_reference)
from src.gradients.isdf_second_derivative import InterpolatedExchange


class FourCentreExchange:
    """K(omega) on four-centre integrals and its nuclear derivatives at fixed
    AO densities, contracted directly: no four-index tensor is formed.

    K^x[X] is made for every coordinate x in one pass over the derivative
    integrals and held per density X, so a density that stays the same over
    the directions of a Hessian costs one pass (`columns` reads a pair with
    either of its two densities held)."""

    def __init__(self, mol, omega):
        self.mol, self.omega = mol, omega
        self._held = {}

    def scoped(self):
        """The same operator with its own store, starting from what this one
        holds: the densities of one Lagrangian go when it does."""
        out = copy.copy(self)
        out._held = dict(self._held)
        return out

    def matrices(self, X):
        """(natm, 3, nao, nao): K^x[X], X symmetric, for every coordinate."""
        key = np.ascontiguousarray(X).tobytes()
        if key not in self._held:
            self._held[key] = self._matrices(np.asarray(X, float))
        return self._held[key]

    def _matrices(self, X):
        mol, nao = self.mol, self.mol.nao
        out = np.empty((mol.natm, 3, nao, nao))
        with mol.with_range_coulomb(self.omega):
            for a, (sh0, sh1, p0, p1) in enumerate(mol.aoslice_by_atom()):
                k, on_atom = rhf_hessian._get_jk(
                    mol, 'int2e_ip1', 3, 's2kl',
                    ['li->s1kj', -X[:, p0:p1], 'jk->s1il', -X],
                    shls_slice=(sh0, sh1) + (0, mol.nbas) * 3)
                k[:, p0:p1] += on_atom
                out[a] = k + k.transpose(0, 2, 1)
        return out

    def matrix(self, v, X):
        """K^v[X] along v (natm, 3)."""
        return np.einsum('ax,axmn->mn', v, self.matrices(X), optimize=True)

    def first(self, A, B):
        """(natm, 3): Tr[A K^x[B]] = Tr[B K^x[A]]; the held one of the two
        is read, A's made where neither is."""
        if np.ascontiguousarray(B).tobytes() in self._held:
            A, B = B, A
        return np.einsum('axmn,mn->ax', self.matrices(A), B, optimize=True)

    def fixed_second(self, A, B):
        """(natm, natm, 3, 3): Tr[A K^xy[B]], A and B symmetric.

        The contractions are pyscf's Hartree-Fock ones (`_partial_hess_ejk`,
        whose exchange energy is Tr[D K[D]] / 4), one density inside the
        exchange build and the other traced with it, averaged over which is
        which."""
        mol, nao = self.mol, self.mol.nao
        natm, slices = mol.natm, mol.aoslice_by_atom()
        inner, outer = (A, B), (B, A)
        out = np.zeros((natm, natm, 3, 3))

        def screen(key, intor):
            # the densities' bounds are set once, over whole densities: the
            # contractions below hand slices of them
            opt = rhf_hessian._make_vhfopt(mol, None, key, intor)
            if opt is not None:
                opt.set_dm([A, B], mol._atm, mol._bas, mol._env)
                opt._dmcondname = None
            return opt

        def contract(intor, aosym, scripts, opt, shls=None):
            """[one (9, ...) block per script], for both inner densities."""
            flat = [s for pair in scripts for s in pair]
            return rhf_hessian._get_jk(mol, intor, 9, aosym, flat,
                                       shls_slice=shls, vhfopt=opt)

        with mol.with_range_coulomb(self.omega):
            same = screen('ipip1', 'int2e_ipip1ipip2')
            pair = screen('ipvip1', 'int2e_ipvip1ipvip2')
            cross = screen('ip1ip2', 'int2e_ip1ip2')
            diag = contract('int2e_ipip1', 's2kl',
                            [('jk->s1il', d) for d in inner], same)
            for a, (sh0, sh1, p0, p1) in enumerate(slices):
                shls = (sh0, sh1) + (0, mol.nbas) * 3
                for d, o in zip(diag, outer):
                    out[a, a] += np.einsum('kpq,pq->k', d[:, p0:p1],
                                           o[p0:p1]).reshape(3, 3)
                blocks = contract('int2e_ip1ip2', 's1',
                                  [('li->s1kj', d[:, p0:p1]) for d in inner]
                                  + [('lj->s1ki', d) for d in inner],
                                  cross, shls)
                whole, on_atom = blocks[:2], blocks[2:]
                other = contract('int2e_ipvip1', 's2kl',
                                 [('li->s1kj', d[:, p0:p1]) for d in inner],
                                 pair, shls)
                for k, k_a, k_o, o in zip(whole, on_atom, other, outer):
                    k[:, :, p0:p1] += k_a
                    k += k_o.transpose(0, 2, 1)
                    for b in range(a + 1):
                        q0, q1 = slices[b, 2:]
                        out[a, b] += np.einsum('kpq,pq->k', k[:, q0:q1],
                                               o[q0:q1]).reshape(3, 3)
        for a in range(natm):
            for b in range(a):
                out[b, a] = out[a, b].T
        return 2.0 * out

    def columns(self, v, held, pairs):
        """(natm, 3) (module docstring); nothing of the second derivative
        depends on the direction here."""
        out = np.zeros((self.mol.natm, 3))
        for A, B in pairs:
            if np.any(A) and np.any(B):
                out += self.first(A, B)
        return out


_LONG_RANGE = weakref.WeakKeyDictionary()
_DERIVATIVES = weakref.WeakKeyDictionary()


def long_range_exchange(mf):
    """(weight, FourCentreExchange) of the reference's long-range channel,
    held while `mf` lives; None where its exchange is the bare one alone."""
    channels = exchange_channels(mf)
    if len(channels) == 1:
        return None
    if mf not in _LONG_RANGE:
        (_, _), (omega, weight) = channels
        _LONG_RANGE[mf] = (weight, FourCentreExchange(mf.mol, omega))
    return _LONG_RANGE[mf]


def pyscf_reference(mf):
    """The mean field whose pyscf Hessian object covers `mf` but for
    `separate_exchange_derivatives`: `mf` itself, its exchange-free reference
    on ISDF-K, or the one that keeps the bare channel alone on a
    density-fitted range-separated hybrid."""
    realization = exchange_realization(mf)
    if realization == 'isdf':
        return exchange_free_reference(mf)
    if realization == 'df' and long_range_exchange(mf) is not None:
        return full_range_reference(mf)
    return mf


def separate_exchange_derivatives(mf):
    """(K^x[D] as (natm, 3, nao, nao), Tr[D K^xy[D]] as (natm, natm, 3, 3))
    of the exchange `pyscf_reference` leaves out, with its channels' weights
    and at the mean field's own density: its share of the skeleton Fock
    derivative (times -1/2) and of the mean field's Hessian (times -1/4).
    None where nothing is left out. Held while `mf` lives, for its last
    density: a state model converges one mean field again in other charges."""
    realization, D = exchange_realization(mf), mf.make_rdm1()
    kept = _DERIVATIVES.get(mf)
    if kept is not None and np.array_equal(kept[0], D):
        return kept[1]
    natm, nao = mf.mol.natm, mf.mol.nao
    channels = exchange_channels(mf)
    if realization == 'isdf' and any(w for _, w in channels):
        exchange = InterpolatedExchange(mf, channels)
        directions = np.eye(3 * natm).reshape(-1, natm, 3)
        exchange.expect(directions)
        fixed = exchange.fixed_second(D, D)
        first, columns = zip(*((exchange.matrix(v, D),
                                exchange.columns(v, (D, D), []))
                               for v in directions))
        columns = np.array(columns) + exchange.rest()
        held = (np.array(first).reshape(natm, 3, nao, nao),
                fixed + columns.reshape(natm, 3, natm, 3).transpose(
                    0, 2, 1, 3))
    elif realization == 'df' and len(channels) > 1:
        weight, exchange = long_range_exchange(mf)
        held = (weight * exchange.matrices(D),
                weight * exchange.fixed_second(D, D))
    else:
        held = None
    _DERIVATIVES[mf] = np.array(D), held
    return held
