"""
evGW: the quasiparticle energies reinjected into G and P0 until convergence.

G0W0 evaluates the self-energy once, on the mean field's own eigenvalues. Here
the whole spectrum is updated, fed back into the Green's function and the
polarizability, and the cycle repeated to a fixed point:

    eps_qp, info = evgw_eigenvalues(mf, mol, mode='space-time')
    info['cycles'], info['converged'], info['residual_untested']

evGW0 feeds it back into the Green's function alone, `screening='fixed'`: the
mean field's P0 and W stay and the poles of Sigma_c move, on the Casida route.

The equation stays ANCHORED on the mean field. w = eps_p^MF + <Sigma_x - v_xc>
+ Re Sigma_c(w) with Sigma_c screened by the current iterate (evGW) or by the
mean field with its poles at the iterate (evGW0)

In a continuum every cycle carries Duchemin's Eq. (18) INSIDE that equation,
as the paper does: the iterate that builds G (and W) already holds the shifted
levels, so Sigma_c moves with them and the fixed point realizes the whole
shift. G0W0 adds the shift after its solve instead (`reaction_field.
shift_after_solve`, keyed on the anchor every cycle hands the route); doing
that here too would count it a second time on top of the shifted levels.
"""

import numpy as np

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import HARTREE_TO_EV
from src.Base.numerics.numerics import (numerics_or_default,
                                        refuse_surface_self_energy)
from src.Base.pyscf.pyscf_interface import get_orbital_energies
from src.Solvers.diis import DIIS
from src.SingleReference.GW import qp_energy  # module import: it imports this file

#: What the iterate screens: P0 and W rebuilt from it (evGW), or the mean
#: field's kept and only the poles of Sigma_c moved (evGW0).
SCREENINGS = ('updated', 'fixed')


class EvGWNotConverged(RuntimeWarning):
    """The evGW loop ended without a fixed point: the spectrum returned is the
    last iterate, its record says info['converged'] False, and the named
    flag 'evgw_not_converged' is raised (refuse inputs, warn numerics), as
    qsGW's `QsGWNotConverged`."""


class EvGWLevelHeld(RuntimeWarning):
    """A level whose quasiparticle equation had no root in a cycle of evGW
    keeps the energy it came into the cycle with, so that the others can
    converge. Named with the flag 'evgw_level_held'; its energy solves
    nothing."""


def shifted_mean_field(mf, eps):
    """
    `mf` carrying `eps` in place of its own eigenvalues.

    A shallow copy through PySCF's own `copy`, so every integral, fit, cavity
    and the direct-SCF optimizer the reference already holds is shared once
    per cycle. `copy.copy` would go through the pickle hooks of the mean
    field, which drop that optimizer, and a J/K build on a molecule too large
    for the in-core branch then fails on the copy.
    """
    out = mf.copy()
    out.mo_energy = np.asarray(eps, float)
    return out


def quasiparticle_spectrum(mf, mol, mode, eps_anchor, spin_channel='alpha',
                           **route_kw):
    """
    Every orbital's G0W0 energy of one spin channel in Hartree, screened
    with the spectrum `mf` carries and anchored on `eps_anchor`.
    """
    n = np.asarray(get_orbital_energies(mf, representation='spatial')).shape[-1]
    out = qp_energy.calc_qp_energy(mf, selfenergy='GW', polarizability='RPA',
                                   mode=mode, state=list(range(n)),
                                   eps_anchor=eps_anchor,
                                   spin_channel=spin_channel, **route_kw)
    if isinstance(out, dict):
        out = [out[p]['GW'] for p in range(n)]
    return np.asarray(out, float) / HARTREE_TO_EV


def evgw_eigenvalues(mf, mol=None, mode='space-time', screening='updated',
                     converge_on=None, eps_init=None, update=None,
                     verbose=False, **route_kw):
    """(eps_qp, info): the eigenvalue-self-consistent GW spectrum, in Hartree.

    `eps_qp` is the full array -- every orbital is updated (unless `update`
    holds some at the mean field) and every orbital screens.

    mode: 'casida', 'imagfrequency' or 'space-time', and `route_kw` goes to
        that route: the Casida route's step takes it by name, the others
        through `calc_qp_energy`.
    screening: 'updated' (evGW) rebuilds P0 and W from the iterate every
        cycle; 'fixed' (evGW0) keeps the mean field's and moves the poles of
        Sigma_c alone, on the Casida route.
    converge_on: orbitals whose movement decides convergence. Default is the
        HOMO and the LUMO.
    numerics: in `route_kw`, the one `Numerics` of the run, which the route
        reads too; its evgw section holds the loop's tol (max |delta eps|
        over `converge_on`, Hartree), max_cycle, diis_size (0: linear mixing
        by damping, eps <- (1 - d) eps_new + d eps_old) and diis_start. A
        loop that has not converged in max_cycle cycles returns its last
        iterate with info['converged'] False and an `EvGWNotConverged`
        warning. A level without a root in a cycle keeps its energy there;
        those of the last cycle are info['held'], with an `EvGWLevelHeld`
        warning, and with one of `converge_on` among them the loop has not
        converged.
    eps_init: the first iterate, default the mean field's eigenvalues; a
        converged spectrum handed in tests whether it is a fixed point.
    update: orbitals allowed to move, as flat (channel, orbital) indices.
        Default None updates every one, which is evGW as defined. Restricting
        it holds the rest at their mean-field values in G and P0, and hence in
        W -- the windowed self-consistency several codes use. It exists because
        a deep core state 300-500 eV from mu is continued to the real axis by
        Pade, where that continuation is least reliable: G0W0 reports such an
        energy but never uses it, while evGW feeds it back into the screening.
        Freezing the states outside a frontier window is how that feedback is
        separated from the self-consistency itself. Under evGW0 the screening
        is the mean field's anyway, so a frozen orbital is held in G alone. An
        `eps_init` is taken at the mean field on the frozen orbitals, so the
        first cycle already screens with them held.

    An unrestricted reference is driven channel by channel: the spectrum is
    (2, nmo), the anchor and the convergence test are per channel, DIIS runs
    on both at once. Every mode serves it; on the imaginary-axis modes each
    channel's step rebuilds the one W from both spins of the iterate.
    """
    mol = mf.mol if mol is None else mol
    refuse_surface_self_energy(
        route_kw.get('numerics'), 'evgw_eigenvalues',
        'the loop runs on the self-energy of its mode.')
    loop = numerics_or_default(route_kw.get('numerics')).evgw
    tol, max_cycle, diis_size, diis_start, damping = (
        loop.tol, loop.max_cycle, loop.diis_size, loop.diis_start, loop.damping)
    if mode not in qp_energy.EVGW_MODES:
        raise ValueError(f'mode={mode!r}: choose one of '
                         f'{sorted(qp_energy.EVGW_MODES)}')
    mode = qp_energy.EVGW_MODES[mode]
    if screening not in SCREENINGS:
        raise ValueError(f'screening={screening!r}: choose one of {SCREENINGS}')
    if screening == 'fixed' and mode != 'casida':
        raise NotImplementedError(
            f"screening='fixed' (evGW0) runs on the Casida route; mode={mode!r} "
            f"builds chi0 from the spectrum it is handed, so its W would follow "
            f"the iterate")
    label = 'evGW0' if screening == 'fixed' else 'evGW'
    eps0 = np.asarray(get_orbital_energies(mf, representation='spatial'), float)
    unrestricted = eps0.ndim == 2
    channels = ('alpha', 'beta') if unrestricted else ('alpha',)
    nmo = eps0.shape[-1]
    noccs = tuple(mf.nelec) if unrestricted else (mol.nelectron // 2,)
    states = np.arange(nmo)
    # The convergence test on the flattened (channel, orbital) vector; for a
    # restricted reference that is the orbital index itself.
    if converge_on is None:
        converge_on = [s * nmo + p for s, n in enumerate(noccs) for p in (n - 1, n)]
    flat = np.arange(len(channels) * nmo)
    tested = np.intersect1d(np.atleast_1d(converge_on).astype(int), flat)
    if tested.size == 0:
        raise ValueError('converge_on and states do not overlap, so nothing '
                         'would decide convergence')
    untested = np.setdiff1d(flat, tested)
    moving = (flat if update is None
              else np.intersect1d(np.atleast_1d(update).astype(int), flat))
    if moving.size == 0:
        raise ValueError('update selects no orbital, so the spectrum could '
                         'never move and the loop would be a fixed point of '
                         'nothing')
    frozen = np.setdiff1d(flat, moving)

    if mode == 'casida':
        # the Casida step reads no grid or quadrature: the loop's settings
        # were read above
        step = qp_energy.casida_evgw_step(
            mf, mol, screening,
            **{k: v for k, v in route_kw.items() if k != 'numerics'})
    else:
        def step(eps):
            view = shifted_mean_field(mf, eps)
            return np.array([quasiparticle_spectrum(view, mol, mode, eps0,
                                                    spin_channel=ch, **route_kw)
                             for ch in channels]).reshape(eps0.shape)

    eps = eps0.copy() if eps_init is None else np.asarray(eps_init, float).copy()
    if eps.shape != eps0.shape:
        raise ValueError(f'eps_init has shape {eps.shape}, the spectrum {eps0.shape}')
    if frozen.size:
        np.put(eps, frozen, eps0.ravel()[frozen])
    history, untested_history = [], []
    converged, held = False, np.zeros(0, int)
    accel = DIIS(int(diis_size), 'legacy', start_iter=int(diis_start)) if diis_size else None
    for cycle in range(int(max_cycle)):
        eps_new = step(eps)
        if frozen.size:
            # Held at the mean field, so they screen but never carry their own
            # correction back into W.
            flat_new = np.array(eps_new, float).ravel()
            flat_new[frozen] = eps0.ravel()[frozen]
            eps_new = flat_new.reshape(eps0.shape)
        # One level without a root would turn W, and with it every level, NaN.
        held = np.flatnonzero(~np.isfinite(np.ravel(eps_new)))
        eps_new = np.where(np.isfinite(eps_new), eps_new, eps)
        residual = (eps_new - eps).ravel()
        delta = float(np.abs(residual[tested]).max())
        rest = (float(np.abs(residual[untested]).max())
                if untested.size else 0.0)
        history.append(delta)
        untested_history.append(rest)
        if verbose:
            top = np.atleast_2d(eps_new)[0]
            gap = (top[noccs[0]] - top[noccs[0] - 1]) * HARTREE_TO_EV
            print(f'  {label} cycle {cycle + 1:2d}  max|d eps| '
                  f'{delta * HARTREE_TO_EV:9.6f} eV   gap {gap:8.4f} eV'
                  f'   (untested {rest * HARTREE_TO_EV:8.5f} eV)')
        # a held level of `converge_on` stands still without having converged:
        # the loop goes on while the others move, for it may find its root
        stuck = np.isin(held, tested).any()
        if delta < tol and (not stuck or rest < tol):
            eps = eps_new
            converged = not stuck
            break
        # DIIS extrapolates the whole spectrum against the whole residual: the
        # map being accelerated is the one on all of it, whatever subset is
        # tested for convergence.
        entered = eps
        if accel is not None:
            eps = accel.update(eps_new.ravel(), residual).reshape(eps0.shape)
        else:
            eps = (1.0 - damping) * eps_new + damping * eps
        if held.size:
            # the extrapolation would move a held level along its iterates
            eps = np.array(eps, float)
            np.put(eps, held, entered.ravel()[held])

    info = {'cycles': len(history), 'converged': converged,
            'frozen': frozen,
            'history': history, 'states': states, 'mode': mode,
            'screening': screening, 'converge_on': tested,
            'residual_untested': untested_history[-1],
            'eps_mean_field': eps0, 'shift': eps - eps0, 'held': held}
    if held.size:
        names = ', '.join(
            f'{p % nmo}' + (f' ({channels[p // nmo]})' if unrestricted else '')
            + f' at {float(np.ravel(eps0)[p]):.4f} Ha' for p in held.tolist())
        flag('evgw_level_held',
             f'{label}: no root of the quasiparticle equation in the last '
             f'cycle for orbital {names} (mean-field energy). Each stays '
             f'where the loop had it, an energy that solves nothing.',
             EvGWLevelHeld, stacklevel=2)
    if not converged:
        flag(
            'evgw_not_converged',
            f'{label} not converged after {len(history)} of '
            f'max_cycle = {max_cycle} cycles, '
            + (f'max |delta eps| = {history[-1]:.3e} Ha '
               f'({history[-1] * HARTREE_TO_EV:.4f} eV) against tol = '
               f'{tol:.3e} Ha. The spectrum returned is the last iterate, not '
               f'a fixed point; raise max_cycle or damping.'
               if history[-1] >= tol else
               'since a level that decides convergence has no root.'),
            EvGWNotConverged, stacklevel=2)
    return eps, info
