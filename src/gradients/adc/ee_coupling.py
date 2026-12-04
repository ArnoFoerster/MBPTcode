"""Derivative couplings between two ADC(2) excited states of one spin, on the
roots of one spectrum (gradients.adc.ee_spectrum.ADC2Spectrum).

THE COUPLING. In the intermediate-state representation an ADC(2) state is
the eigenvector X_n of the symmetric secular matrix M in an orthonormal
basis of intermediate states, so between two roots of one channel

    d_mn = <m| d/dR n> = <m|dM/dR|n> / (E_n - E_m),

the amplitude term of the coupling: the rotation of one eigenvector into
the other as the matrix changes. This is the d of the second-order
spin-vibronic sum (`properties.spin_vibronic`, Eq. (1)), whose path to a
state n carries d_n1 V_n and diverges as 1 / (E_1 - E_n). The motion of the
intermediate-state basis itself is not in d: it belongs to the rest D of that
equation, the derivative of the element at fixed eigenvectors
(`properties.adc2_spin_vibronic`).

THE NUMERATOR is the excitation gradient's reverse pass with an interstate
seed: <l|dM|r> = sqrt(t1_l t1_r) T(l, r) with the pieces of T from
SingleReference.ADC.eeADC.ee_pair_density, one correlation force (the
orbital response in one Z-vector, `df_correlation_force.correlation_force`
or its tiled route) and no MP2 or Hartree-Fock term: an element between
two excited states. Its derivative is symmetric in the pair, and at l = r
it is the root's own excitation gradient.

THE GAUGE. That correlation force takes the Fock derivative in a
non-canonical basis and keeps no canonical condition inside the active
occupied or the virtual block (the frozen core keeps its canonical
separation from the active occupied orbitals, as in the force), so the
orbitals, and with them the intermediate states, move in the symmetric
gauge: the antisymmetric part of their rotation inside each block is zero.
An off-diagonal element is not invariant under that choice (a rotation K of
the intermediate states moves <m|dM|n> by (E_m - E_n) <m|K|n>); the part
of d that grows as 1 / (E_n - E_m) is, and the rest moves between d and D.
`properties.adc2_spin_vibronic` takes D in the same gauge, so the sum is
the derivative of the element.

IN A CONTINUUM the couplings are those of the molecule in a frozen reaction
field, the convention of the GW-BSE couplings at a scheme-B minimum
(`photophysics.stages`): the spectrum is taken in the field (h, e) of one
state's equilibrium charges, held fixed, and the field's own nuclear
derivative is left out; the singlets' optical reaction field enters the
singles block (and its orbital term the Z-vector) with the medium's
response matrix and grid potentials held fixed as well.

ROUTES. The dense reference holds every tensor whole and is serial; the
tiled route runs on the fold's occupied tiles and ranks with the same bits
on every rank, as the spectrum's MP2 model's force route decides
(`state_models.tiled_force_route`). SCS-ADC(2) is refused: its spin-orbit
couplings, the only reader, are (`photophysics.minimum.SCS_SOC_REFUSAL`).
"""
import numpy as np
from pyscf import df as pyscf_df

from src.gradients.coupling_gap import gap_rule
from src.Base.utils.parallel.mpi_grid import lockstep
from src.SingleReference.ADC.eeADC.ee_pair_density import pair_pieces
from src.gradients import df_correlation_force as dcf
from src.gradients import df_correlation_force_tiled as tcf
from src.gradients.adc.ee_gradient import lr_terms
from src.gradients.adc.ee_spectrum import require_solving_comm
from src.gradients.df_factors import DFFactors
from src.gradients.state_models import tiled_force_route


def _unit(op, y, omega, t1):
    return op, np.asarray(y, float) / np.linalg.norm(y), float(omega), float(t1)


def _require_pair(spectrum, m, n):
    """The two roots ((op, y, omega, t1) each) of one spin of an ADC(2)
    spectrum, refused for another pair."""
    if spectrum.method != 'adc2':
        raise ValueError(f'ADC(2) derivative couplings on a {spectrum.method!r} '
                         'spectrum: only plain ADC(2) has spin-orbit couplings to '
                         'read them, SCS-ADC(2) none')
    if m == n:
        raise ValueError('a derivative coupling needs two different roots')
    if m[0] != n[0]:
        raise ValueError(f'{m!r} and {n!r} are of different spin')
    return _unit(*spectrum.root(m)), _unit(*spectrum.root(n))


def _lr_extra(pp, spectrum, C, nocc, nmo):
    """Y_extra of the singles terms' optical reaction field, None without
    one (ee_gradient.lr_terms with the pair weight in place of t1)."""
    out = None
    for lam, pc in pp.lr:
        Y, _ = lr_terms(pc, spectrum.lr_environment, spectrum.mol, C, spectrum.frozen,
                         nocc, nmo, lam)
        if Y is not None:
            out = Y if out is None else out + Y
    return out


def _dense(spectrum, op, pp, flags):
    """<l|dM|r> (natm, 3) on the dense reference."""
    mol, mf, nf = spectrum.mol, spectrum.mf, spectrum.frozen
    C = np.asarray(mf.mo_coeff)
    nmo, nocc = C.shape[1], mol.nelectron // 2
    no, nv = op.no, op.nv
    naux = pp.GL.shape[1]
    o, v = slice(nf, nocc), slice(nocc, nmo)
    gamma = np.zeros((nmo, nmo))
    gamma[o, o], gamma[v, v] = pp.g_oo, pp.g_vv
    Gam = np.zeros((nmo, nmo, naux))
    Gam[o, v] = pp.GL.reshape(no, nv, naux)
    Gam[o, o] = pp.Goo
    Gam[v, v] = np.einsum('ka,kbP->abP', pp.y, pp.Xvv.reshape(-1, nv, naux))
    ri = dcf.RIFactors(mol, mf, spectrum.auxbasis, spectrum.numerics)
    F, _, _ = dcf.correlation_force(mol, mf, ri, gamma, Gam, nf,
                                    _lr_extra(pp, spectrum, C, nocc, nmo),
                                    spectrum.numerics, flags)
    return F


def _tiled(spectrum, op, pp, flags):
    """<l|dM|r> (natm, 3) on the fold's tiles and ranks, a collective."""
    mol, mf, nf = spectrum.mol, spectrum.mf, spectrum.frozen
    C = np.asarray(mf.mo_coeff)
    nmo, nocc = C.shape[1], mol.nelectron // 2
    factors = DFFactors.of_fold(op)
    d = tcf.FactoredDerivatives(pp.g_oo, pp.g_vv, pp.GL, pp.Goo, pp.Xvv, pp.y)
    Bc = factors.core_factors(mol, mf, nf, spectrum.auxbasis) if nf else None
    auxmol = pyscf_df.addons.make_auxmol(mol, spectrum.auxbasis)
    F, _, _ = tcf.correlation_force(mol, mf, factors, auxmol, d, nf, Bc,
                                    _lr_extra(pp, spectrum, C, nocc, nmo),
                                    numerics=spectrum.numerics, flags=flags)
    return F


def interstate_numerator(spectrum, m, n, route=None):
    """(<m|dM/dR|n> (natm, 3) in Hartree/Bohr, info) between two roots of one
    spin of `spectrum` (keys (spin, k)), symmetric in the pair (module
    docstring). route: 'dense' or 'tiled'; None takes the spectrum's MP2
    model's force route, and the tiled one for a fold over several ranks. info: route, omega of each root, the Z-vector's
    flags ({'flag', 'message'} each, empty when clean). Under ranks the
    tiled route is a collective and every rank returns rank 0's bits; the
    dense one runs serially on every rank. Refused on another communicator
    than the one the spectrum was solved on (ee_spectrum.require_solving_comm)."""
    require_solving_comm(spectrum, 'an ADC(2) interstate numerator')
    (op, yl, oml, t1l), (_, yr, omr, t1r) = _require_pair(spectrum, m, n)
    ranks = 1 if op.comm is None else op.comm.Get_size()
    if route is None:
        # the dense reference is serial: a fold over ranks takes the tiled route
        route = ('tiled' if ranks > 1 or tiled_force_route(spectrum.force_route, spectrum.mol)
                 else 'dense')
    if route == 'dense' and ranks > 1:
        raise ValueError("route='dense' on a fold distributed over ranks: the dense "
                         'reference is serial')
    if spectrum.auxbasis is None:
        raise ValueError('the spectrum names no correlation fit (auxbasis): its '
                         'couplings differentiate that fit')
    flags = []
    if route == 'dense':
        pp = pair_pieces(op, (yl, oml), (yr, omr), 'dense', numerics=spectrum.numerics)
        F = _dense(spectrum, op, pp.scaled(np.sqrt(t1l * t1r)), flags)
    elif route == 'tiled':
        pp = pair_pieces(op, (yl, oml), (yr, omr), 'tiled', numerics=spectrum.numerics)
        F = _tiled(spectrum, op, pp.scaled(np.sqrt(t1l * t1r)), flags)
    else:
        raise ValueError(f"route={route!r}: 'dense' or 'tiled'")
    F = lockstep(np.asarray(F, float))
    return F, {'route': route, 'omega': (oml, omr), 'flags': flags}


def derivative_coupling(spectrum, m, n, route=None, below_gap='refuse'):
    """(d_mn (natm, 3) in 1/Bohr, info): <m|dM/dR|n> / (E_n - E_m) between two
    roots of one spin of `spectrum`, antisymmetric in the pair (module
    docstring). info: the numerator's, plus gap (E_n - E_m, Hartree) and
    numerator (natm, 3). A pair closer than COUPLING_GAP_MIN is refused
    (below_gap='refuse') or its coupling is NaN and flagged, with no
    numerator computed ('undefined', `coupling_gap.gap_rule`)."""
    gap = float(spectrum.omega[n[0]][n[1]] - spectrum.omega[m[0]][m[1]])
    if below_gap == 'undefined' and m != n and m[0] == n[0]:
        # two roots of one spin: NaN before any numerator where the gap is
        # too small (the refusals of another pair stay the numerator's)
        nan = gap_rule(below_gap, gap, m, n, spectrum.mol)
        if nan is not None:
            return nan, {'route': route, 'flags': [], 'gap': gap,
                         'numerator': None, 'undefined': True}
    num, info = interstate_numerator(spectrum, m, n, route)
    gap_rule(below_gap, gap, m, n, spectrum.mol)
    return num / gap, dict(info, gap=gap, numerator=num)
