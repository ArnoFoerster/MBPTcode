"""Self-consistent state-specific solvation, independent of both the medium and
the electronic-structure method.

Two contracts meet here and nowhere else:

    the medium (src.environments.reaction_field.ReactionField): the potential of a
        density on its sites, the induced charges q = Q V (static or fast), and
        the one-electron operator of given charges;
    the state (src.gradients.state_models): called with an external
        one-electron operator h and a constant e, it returns its energy E in
        H_vac + h + e and its orbital-relaxed density D_eff = dE/dh (AO,
        spin-summed). Hartree-Fock, MP2 and ADC(2) states are all the same thing
        to this module.

The functional. With E(q) the state's energy in the field of fixed charges q,

    G(q) = E(q) - (1/2) q^T Q_s^-1 q

is stationary where q = Q_s V_tot(D_eff) (Hellmann-Feynman holds for E(q)
because D_eff is the relaxed density), and there G = E - (1/2) q . V_tot. Each
cycle reports G(q) itself, at the charges q the state was solved in: its
error is second order in q - q*, where E - (1/2) q . V_tot(D(q)) would be
first order. This
is the PTED coupling of Lunkenheimer and Koehn (J. Chem. Theory Comput. 9, 977
(2013)) and Haettig and Pausch (J. Phys. Chem. A 129, 6155 (2025)), with the
relaxed density; its stationarity is what lets a nuclear force add only the
derivative of the medium's own terms.

Non-equilibrium. The charges split into fast (Q_f) and slow (Q_s - Q_f) parts
(the Marcus partition), each answering the solute's potential:

    G(q_f, q_s) = E(q_f + q_s) - (1/2) q_f^T Q_f^-1 q_f - (1/2) q_s^T (Q_s - Q_f)^-1 q_s.

A state B in the slow charges of state A's equilibrium, q_s^A = (Q_s - Q_f) V_A,
held, is stationary in q_f = Q_f V_B:

    G_neq(B | A) = E(q_s^A + q_f) - (1/2) q_f . V_B - (1/2) q_s^A . V_A.

G_neq(A | A) = G_eq(A); with Q_s = Q_f there are no slow charges. At one
geometry,

    absorption   G_neq(X | S0) - G_eq(S0)      (at the S0 minimum)
    emission     G_eq(X) - G_neq(S0 | X)       (at the X minimum)

(Cammi and Mennucci, J. Chem. Phys. 110, 9877 (1999); Cossi and Barone,
J. Chem. Phys. 112, 2427 (2000)). Adiabatic energies are differences of G_eq
at each state's own minimum.

Vertical energies (`vertical_energies`). The absorption needs S0's
equilibrium loop and the state's loop in S0's slow charges; the emission also
the state's own equilibrium loop and S0's loop in its slow charges. Where the
state breaks in a cycle of its own equilibrium loop (a `StepFailed`: an
imaginary Casida root in the state's strengthened field, a lost
quasiparticle root), that loop and the one that needs it are NaN, warned
about and flagged 'solvation_loop_state_failed', and the absorption is
computed as it would have been.

The force of G_eq (stationary in q and in the state's own parameters):

    dG/dR = F_state(q)  +  d/dR [(1/2) V(D_eff)^T Q_s V(D_eff)]|_D_eff
            + sum_LR w d/dR [(1/2) V_e(rho_t)^T Q_f V_e(rho_t)]|_rho_t,

F_state the method's force in the fixed charges with the external operator's
own derivative left out (state.force), the second term the medium's at the
fixed relaxed density, the last the medium's part of a method's LR terms
(Haettig and Pausch Eqs. 40-47). A minimum of G_eq is the structure an
emission or an adiabatic energy starts from.

The force of G_neq(X | S0) (`force_neq`), the slow charges those of S0's own
equilibrium at every geometry, q_s = M V_0 with M = Q_s - Q_f and V_0 the
potential of S0's density: stationary in q_f and in X's parameters, but not
in q_s, which follows S0's loop. With lambda = dG_neq/dq_s = V_X - V_0,

    dG/dR = F_state(q) + d/dR [(1/2) V_X^T Q_f V_X]|_D_X + q_s . dV_X/dR|_D_X
            + d/dR [(1/2) V_0^T M V_0]|_D_0 - q_s . dV_0/dR|_D_0   (q_s held)
            + lambda . dM/dR V_0 + (M lambda) . dV_0/dR|_D_0       (q_s moving)
            + Tr[h(M lambda) dD_0/dR]                              (S0's loop)
            + the LR terms at eps_inf,

the last line the response of S0's self-consistent loop to the charges M
lambda (`ground.loop_response`: a mean field's Z-vector,
src.gradients.scf_loop_response; a ground state with no analytic response
of its relaxed density, the lambda difference of its loop's force,
`loop_response_by_difference`). At eps_s
= eps_inf there are no slow charges and it is the force of G_eq at eps_inf;
for X = S0 lambda vanishes and it is the force of G_eq(S0).

Held slow charges (`held_slow`, `force_held_slow`). A molecule vibrates faster
than the solvent reorients: with q_s = M V fixed at the values of the state's
own equilibrium at R0,

    G_fast(R; q_s) = E(q_s + q_f) - (1/2) q_f^T Q_f^-1 q_f - (1/2) q_s^T M(R)^-1 q_s,

stationary in q_f and in the state's parameters. What is held is the CHARGE of
each site, which rides with the atom that owns the site: a convention. A held
charge per area has the same gradient at R0 and another curvature (up to
7 cm^-1 on formaldehyde in water); it changes the solvent's total charge as
the cavity's areas change, the held charge does not. The last term moves with
the cavity. With u = M^-1 q_s,

    dG_fast/dR = F_state(q) + d/dR [(1/2) V^T Q_f V]|_D + q_s . dV/dR|_D
                 + (1/2) u^T dM/dR u + the LR terms at eps_inf.

At R0 u = V, dG/dq_s = V - u = 0, and this is the force of G_eq: a minimum of
G_eq is one of G_fast. Its curvature is never the smaller
(`gradients.solvated_hessian`), so a saddle of G_eq can pass for a minimum of
G_fast.

The loop. q from the state's gas-phase density, or the start charges q0
handed in; then the state in the field of
q, its relaxed density, the medium's answer; DIIS on q; stop when the largest
change of a charge and of G are below their tolerances, or, in a loop whose
energy alone is taken, once G has settled (Convergence, below). A cycle at zero charges
whose answer is zero (a medium with no response: no sites, or a continuum at
eps = 1) is the fixed point itself and ends the loop at once, converged; the
gas-phase call that set q0 = 0 is that cycle, so such a loop calls the state
once. A loop that stalls under DIIS (`loop_stalled`: over its last
SOLVATION_LOOP_STALL_CYCLES cycles max|dq| does not fall, or falls too slowly
to reach tol_q inside the cap), or diverges under it (`loop_diverging`:
max|dq| rose twice in a row to above SOLVATION_LOOP_DIVERGENCE_Q), goes on
from there with damped steps, q +
SOLVATION_LOOP_DAMPING (q_new - q), in a fresh DIIS (the old steps dropped):
warned (SolvationNotConverged)
and flagged 'solvation_loop_damped', converged or not; one that stalls again
stops there. A loop that reaches
loop_max_cycle first, or stalls again, is a numerical event (the policy: refuse inputs, warn
numerics): it warns (SolvationNotConverged, a RuntimeWarning) and
returns its last cycle -- G at the charges the state was last solved in --
with converged False and the flag 'solvation_loop_not_converged' in its
`flags`, beside the state model's own flags of that cycle (info['flags']); a
force taken on it warns again and is computed there. A state model that
returns no number (a NaN energy: a root the solve did not return,
ee_follow.root_missing) stops the loop at once: the result is NaN, converged
False, with the model's flags and 'solvation_loop_stopped', and its force is
NaN; a walk rejects that step
(properties.optimize.NonFiniteEvaluation). A state model with a linear-response term (its lr_environment) must read
the field's own transition_environment(), the same object: the loop refuses
any other (another cavity or eps_inf would answer the transition density).

Frozen surfaces. A state model whose first evaluation fixes its surface
(`freezes_on_first_call`, a GW-BSE excited state: its chain freezes its
orbital conventions on the mean field of that call) is built in S0's
equilibrium charges at that geometry: its loop needs q0 (those charges), and
one started from no charges in a medium with sites is refused (a chain
frozen on the zero-charge mean field cannot match the orbitals of the
reaction field when diffuse frontier orbitals rotate in it).
`vertical_energies` starts both loops of the state from S0's; the solvated
surface (`src.gradients.solvated_surface`) runs S0's loop first where it has
no charges to start from.

Convergence. A loop converges when max|dq| < loop_tol_q and |dG| <
loop_tol_energy. A loop whose energy alone is taken (equilibrate(...,
settle=True): the vertical energies' loops and a state's loop in another's
slow charges) also converges when G has settled: |dG| below
max(loop_tol_energy, LOOP_SETTLED_SCF_FACTOR x the SCF's conv_tol) on two
consecutive cycles with max|dq| below LOOP_SETTLED_Q_FACTOR x loop_tol_q
(`settled_tolerances`). G is stationary in the charges, so the last decade of
max|dq| moves it at second order, while the state's own SCF leaves G jittering
at about its conv_tol: a loop held to loop_tol_q alone runs cycles that change
nothing but that jitter. The charges, the density and a force are first order
in that decade, so a loop whose force or density is taken (a surface's, a
walk's, the loop response) never settles: it runs to its tolerances.

Stopping early. equilibrate(..., stop=callable) also ends a loop when
stop(cycle, q, q_new, r) is true for a cycle (r the state's answer in the
charges q, q_new the medium's answer to it), whatever the tolerances say: the
result is converged at that criterion, `stopped_early` True (False for a loop
that met its tolerances). A walk ties it to its gradient
(src.gradients.solvated_surface): the force taken on such a loop is off by
first order in the charges' residual q_new - q, and `residual_force` is the
residual's direct electrostatic force on the solute, the estimate the walk
scales. A loop with a stop criterion keeps no checkpoint.

Checkpoint. equilibrate(..., checkpoint=path) writes, after every cycle,
what the next cycle starts from (src.Base.utils.record_io, atomic): the charges, the
cycle history and G, the DIIS steps taken (replayed into a fresh DIIS on
resume, so its extrapolation is the same to the bit) and the state model's own
`checkpoint()` (its SCF warm start; a GW-BSE model also the first call that
fixed its surface). A loop started again on the same path resumes after the
last cycle written and gives the uninterrupted run's G, charges and density
bit for bit; a file written for another loop is refused: other nuclei,
medium (`field.identity()`: eps_s, eps_inf, model and the cavity's sites and
areas), state (`state.identity()`: model, method settings, spin, root), slow
charges, start or tolerances. The loop's own events go with it: its
surfaces rebuilt so far (`refreezes`, below) and the flags it raised, so a
resumed loop's result holds those of the cycles before the stop. Only rank
0 reads and writes the file (a path may be node-local); the other ranks take
rank 0's. A state model without checkpoint() / restore() / identity() is
refused when a checkpoint is asked for.

Several starts. Where two states of one multiplicity but different polarity
lie close, the loop can converge, unflagged, to either of two self-consistent
solutions, depending on its start: in its own charges each is the state asked
for (a less polar state from the default start, a charge-transfer-like one,
lower by tens of meV, from charges of that character). `equilibrate_starts(make_state, field, starts)` runs the loop from
the default start and from each named start in `starts` (another state's
converged charges at the same geometry, the caller's), each on a fresh state
model, and keeps the converged loop of lowest G; its result records every
start ({'start', 'G', 'cycles', 'converged', 'flags'} each) and the one kept,
and converged loops whose G spread more than the Numerics' loop_start_spread
are a numerical event: warned about (SolvationStartsDisagree) and flagged
'solvation_starts_disagree' on the kept loop. It runs only where the Numerics
asks for it (solvent.loop_multi_start) and a named start exists; otherwise it
is the plain loop, and nothing it returns moves. `vertical_energies` takes
the equilibrium loop of the state so, from S0's charges and its `starts`,
and with make_partner (another state's model, e.g. the other spin's lowest)
from that state's equilibrium charges, its loop run there first.

A surface lost at one geometry. A state model whose frozen surface cannot
be read in the mean field of a later cycle at the same nuclei raises
`StepFailed` (a GW-BSE chain whose conventions, frozen in the first cycle's
charges, no longer match the orbitals of the state's own reaction field:
`gradients.gwbse.conventions.ConventionsLost`). equilibrate(...,
refreeze=True) answers it through the model's `refreeze_here(exc)`: the
model rebuilds its surface at these nuclei (None from it: not an event it
knows, raised on), the cycle is evaluated again in the same charges, and the
loop goes on with its convergence test in G started again; each event is in
the result's `refreezes` ({'cycle', 'lost', 'refrozen', ...} each) and warned
about (SolvationRefrozen, flag 'solvation_loop_refrozen'). A model that
cannot rebuild it, or a rebuilt surface that raises again, ends the loop at
its last cycle (G at the charges the state was last solved in, a NaN result
where there was none), converged False, flagged
'solvation_loop_refreeze_failed'. `vertical_energies` asks for it; a walk's
loops do not, since the walker refreezes the whole surface itself
(`properties.optimize`). A loop with a checkpoint keeps its events in it,
and the model's checkpoint holds the surface it rebuilt (a GW-BSE model:
what its rebuilt chain was built from), so a resumed loop goes on on the
surface the stopped one stood on.

Numerics. The loop's tolerances are those of the `numerics` handed to it, or
else of the state model's own (`state.numerics`, a GW-BSE model's), so one
object is passed once; two different objects are refused.

Over MPI ranks (src.Base.utils.parallel.mpi_grid.current_comm) every rank runs the
loop with its own state and medium objects; the charges, the potential, the
state's energy and relaxed density are rank 0's on every rank each cycle
(lockstep, checked: a broadcast only where the bits differ), the
polarization term too, so every rank takes the same DIIS step and stops at
the same cycle, and the force and the slow charges are rank 0's. Serially the
locksteps are no-ops.
"""
import os

import numpy as np
from pyscf import lib

from src.Base import progress
from src.Base.numerical_flags import flag
from src.Base.factorization.separable_ri import UnrepresentedOrbitals
from src.Base.stability_record import measured_min_eig_amb
from src.Base.step_failed import StepFailed, convention_events_handled
from src.Base.numerics.constants import (HELD_SLOW_LOST_Q,
                                         LOOP_RESPONSE_FIELD_STEP,
                                         LOOP_SETTLED_Q_FACTOR,
                                         LOOP_SETTLED_SCF_FACTOR,
                                         SOLVATION_LOOP_DAMPING,
                                         SOLVATION_LOOP_DIVERGENCE_Q,
                                         SOLVATION_LOOP_DIIS_SPACE,
                                         SOLVATION_LOOP_STALL_CYCLES,
                                         VERTICAL_LOOPS_START_AGREE)
from src.Base.numerics.numerics import required_numerics
from src.Base.utils.record_io import read_record, write_record
from src.Base.utils import timing
from src.Base.utils.timing import stage as timed_stage
from src.Base.utils.parallel.mpi_grid import (agreed, broadcast, current_comm,
                                              is_root, lockstep)

#: The version of the checkpoint a loop writes (module docstring).
CHECKPOINT_FORMAT = 1


class SolvationNotConverged(RuntimeWarning):
    """A loop that reached max_cycle with its charges or G still moving more
    than their tolerances (warned, flagged, the last cycle returned)."""


class SolvationRefrozen(RuntimeWarning):
    """A cycle whose state model could not read its frozen surface at these
    nuclei, and rebuilt it there (module docstring, A surface lost at one
    geometry), or could not (the loop ended flagged)."""


class SolvationResumedNearby(RuntimeWarning):
    """A loop resumed from a checkpoint whose slow charges differ from this
    launch's by no more than the loop's own tol_q (`_resume`): the charges of
    a finished loop solved once more, which two solves do not return to the
    bit."""


class SolvationSitesLost(RuntimeWarning):
    """A cavity at displaced nuclei lost sites that held slow charges."""


class SolvationStartsDisagree(RuntimeWarning):
    """Converged loops of one state from different starts whose G spread more
    than loop_start_spread: two self-consistent solutions (warned, flagged,
    the lowest kept; module docstring, Several starts)."""


class LoopResult:
    """The last cycle of a loop.

    energy  G (Hartree); state_energy E(q); polarization the term subtracted
            ((1/2) q^T Q_s^-1 q, or (1/2) q_f^T Q_f^-1 q_f + c_s out of
            equilibrium)
    q       the induced charges; dm_eff the state's relaxed density (AO)
    info    what the state returned for this cycle (method-specific)
    history [(cycle, G, max |dq|, min eig(A-B))]; the last is the lowest
            eigenvalue (Ha) of (A - B) over the cycle's BSE solves, None
            where it measured none (a Tamm-Dancoff solve, or one that did
            not converge); converged False for a loop that reached
            max_cycle (module docstring); stopped_early True for one its
            caller's criterion ended (equilibrate's stop)
    flags   the numerical events G is built on, {'flag': name, 'message':
            text} each: the state model's of the last cycle and
            'solvation_loop_not_converged', 'solvation_loop_stopped',
            'solvation_loop_refrozen' or 'solvation_loop_refreeze_failed'
    refreezes  the surfaces the model rebuilt in the loop (module docstring,
            A surface lost at one geometry), [] for none
    """

    def __init__(self, **kw):
        self.__dict__.update(kw)


def carried(q, keys, field, fill=None):
    """Charges q found on the sites `keys` (a field's `site_keys()` where they
    were found) put on the sites of `field`, the start of its loop at another
    geometry: each site keeps the charge found on the same key, a site that
    was not there takes `fill`'s charge on it (charges on `field`'s own
    sites, e.g. S0's equilibrium there) or zero. A cavity drops and gains
    sites along a walk; carrying by position would put charges on other
    places of the surface even where the count is the same. None where q is
    None or no site is shared. keys None: q was found on `field`'s own
    sites (a start given at its geometry); its size must then be the
    field's."""
    if q is None:
        return None
    q = np.asarray(q, float)
    if keys is None:
        if q.size != field.nsites:
            raise ValueError(f'start charges on {q.size} sites for a field of '
                             f'{field.nsites}, with no site keys to carry them')
        return np.array(q)
    keys, here = np.asarray(keys), np.asarray(field.site_keys())
    if keys.shape != q.shape:
        raise ValueError(f'{q.size} charges with {keys.size} site keys')
    if np.array_equal(keys, here):
        return np.array(q)
    found = dict(zip(keys.tolist(), q.tolist()))
    shared = [k in found for k in here.tolist()]
    if not any(shared):
        return None
    out = (np.zeros(here.size) if fill is None
           else np.array(fill, float, copy=True))
    for i, (k, s) in enumerate(zip(here.tolist(), shared)):
        if s:
            out[i] = found[k]
    return out


def slow_charges(field, dm_eff):
    """(q_s, c_s) of an equilibrium with relaxed density dm_eff: the slow
    charges (Q_s - Q_f) V_tot and the constant (1/2) q_s . V_tot that G_neq of
    another state in them carries."""
    V = field.potential(dm_eff)
    q_s = field.charges(V, 'static') - field.charges(V, 'fast')
    q_s, V = lockstep((q_s, V), check=True)
    return q_s, 0.5 * float(q_s @ V)


def held_slow(field, q_s, self_energy=True):
    """(q_s, c_s) for `equilibrate(slow=)`: slow charges held at q_s on
    `field`'s sites, wherever the nuclei stand, and the constant
    (1/2) q_s^T M^-1 q_s they carry there (module docstring); self_energy
    False leaves the constant out (`force_held_slow`)."""
    q_s = np.asarray(q_s, float)
    if not self_energy:
        return q_s, 0.0
    return q_s, 0.5 * float(q_s @ _slow_potential(field, q_s))


def _slow_potential(field, q_s):
    """u = M^-1 q_s, the potential the slow charges q_s answer; zero where
    there are none."""
    if not np.any(q_s):
        return np.zeros_like(q_s)
    return lockstep(np.linalg.solve(field.response_matrix('static')
                                    - field.response_matrix('fast'), q_s))


def carried_slow(q_s, keys, field, flags=None):
    """Held slow charges found on the sites `keys`, on `field`'s sites
    (`carried`): a site the cavity gained holds none, and what stood on a site
    it lost is dropped; flagged 'solvation_held_charge_lost' where that is more
    than HELD_SLOW_LOST_Q."""
    out = carried(q_s, keys, field)
    if out is None:
        raise ValueError('the held slow charges share no site with this cavity')
    lost = np.abs(np.asarray(q_s)[~np.isin(keys, field.site_keys())]).sum()
    if lost > HELD_SLOW_LOST_Q:
        flag('solvation_held_charge_lost',
             f'{lost:.1e} e of the held slow charges stood on sites this '
             f'cavity has lost (bar {HELD_SLOW_LOST_Q:.0e}): the energy and '
             'the force jump by them', SolvationSitesLost, into=flags)
    return out


def residual_force(field, dm_eff, q, q_new):
    """max |d/dR [(q_new - q) . V_tot(dm_eff)]| (Ha/Bohr): the direct
    electrostatic force of a loop cycle's charge residual on the solute
    (`ReactionField.charge_force`, the sites moving), the first-order part
    of the error of a force taken on that cycle that needs no response of
    the state (module docstring, Stopping early); rank 0's on every rank."""
    r = np.asarray(q_new, float) - np.asarray(q, float)
    if not r.size:
        return 0.0
    dm = np.asarray(dm_eff, float)
    F = field.charge_force(0.5 * (dm + dm.T), r)
    return float(lockstep(np.max(np.abs(F))))


def polarization(field, q, slow=None):
    """The quadratic term of G at the charges q: (1/2) q^T Q_s^-1 q, or with
    slow = (q_s, c_s) (1/2) q_f^T Q_f^-1 q_f + c_s, q_f = q - q_s."""
    if slow is None:
        return 0.5 * float(q @ field.response_solve(q, 'static'))
    q_f = q - slow[0]
    return 0.5 * float(q_f @ field.response_solve(q_f, 'fast')) + slow[1]


def free_energy(state, field, q, slow=None):
    """G(q) of the module docstring at any charges q: the state's energy in
    the charges q minus the quadratic polarization term; with slow = (q_s,
    c_s), q is the total and only q - q_s is free. What each loop cycle
    reports, there with the energy of that cycle's state call."""
    h, e = field.operator(q)
    return state(h, e).energy - polarization(field, q, slow)


def require_field_lr(state, field):
    """Refuse a state whose linear-response term reads a continuum other
    than the field's own (module docstring)."""
    lr = getattr(state, 'lr_environment', None)
    if lr is not None and lr is not field.transition_environment():
        raise ValueError('the state\'s lr_environment is not its field\'s '
                         'transition_environment(): its linear-response term would '
                         'answer on another cavity or eps_inf than the loop\'s '
                         'charges; build the state with field.transition_environment()')


def _identity(state, field, slow, q0, tol_q, tol_energy):
    """What a checkpoint belongs to: the nuclei, the cavity's size, the slow
    charges, the start asked for and the tolerances."""
    mol = state.mol
    return dict(coords=np.asarray(mol.atom_coords(), float),
                charges=np.asarray(mol.atom_charges()), nsites=int(field.nsites),
                medium=field.identity(), state=state.identity(),
                slow=None if slow is None else (np.asarray(slow[0], float),
                                                float(slow[1])),
                q0=None if q0 is None else np.asarray(q0, float),
                tol=(float(tol_q), float(tol_energy)))


def _same(a, b):
    """Two identity trees equal to the bit."""
    if isinstance(a, dict):
        return (isinstance(b, dict) and a.keys() == b.keys()
                and all(_same(a[k], b[k]) for k in a))
    if isinstance(a, (tuple, list)):
        return (isinstance(b, (tuple, list)) and len(a) == len(b)
                and all(_same(x, y) for x, y in zip(a, b)))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b))
    return a == b


def _slow_apart(saved, now):
    """None where two slow entries (the charges and their constant, or None)
    are identical, else (max|dq|, |dc|) between them (inf for an entry that
    is None in one only, or charges on other sites)."""
    if saved is None and now is None:
        return None
    if saved is None or now is None:
        return float('inf'), float('inf')
    (q_old, c_old), (q_new, c_new) = saved, now
    if np.shape(q_old) != np.shape(q_new):
        return float('inf'), float('inf')
    dq = float(np.max(np.abs(np.asarray(q_old) - np.asarray(q_new)), initial=0.0))
    dc = abs(float(c_old) - float(c_new))
    return (dq, dc) if (dq or dc) else None


def _resume(path, state, identity):
    """(the checkpoint at `path` for this loop, (max|dq|, |dc|) of its slow
    charges and their constant against this launch's where they differ by no
    more than the loop's own tol_q and tol_energy, else None), or (None,
    None) when there is no checkpoint; the state model takes its part back
    (module docstring). Everything in the identity but the slow entry is
    compared to the bit, the tolerances included. The slow charges of a loop
    that stands on another loop's converged charges (the non-equilibrium
    loops on S0's) are the same solution within the tol_q of the loop that
    made them, and their constant c_s = (1/2) q_s . V (an energy that G_neq
    carries) within its tol_energy: a finished loop a relaunch solves once
    more returns them only to that."""
    saved = read_record(path) if is_root() and os.path.exists(path) else None
    saved = broadcast(saved, current_comm())
    if saved is None:
        return None, None
    if saved.get('format') != CHECKPOINT_FORMAT:
        raise ValueError(f'{path}: checkpoint format {saved.get("format")!r}, '
                         f'this loop reads {CHECKPOINT_FORMAT}')
    old = saved['identity']
    if not _same(dict(old, slow=None), dict(identity, slow=None)):
        raise ValueError(f'{path} was written for another loop (geometry, cavity, '
                         'start or tolerances): resume it with its own '
                         'settings or write to another path')
    apart = _slow_apart(old['slow'], identity['slow'])
    bar_q, bar_e = float(old['tol'][0]), float(old['tol'][1])
    if apart is not None and (apart[0] > bar_q or apart[1] > bar_e):
        raise ValueError(f'{path} was written for other slow charges: they '
                         f'differ by max|dq| {apart[0]:.3e} (bar, the loop\'s '
                         f'own tol_q: {bar_q:.3e}) and their constant by '
                         f'{apart[1]:.3e} Ha (bar, its tol_energy: '
                         f'{bar_e:.3e}); resume it on its own slow charges '
                         'or write to another path')
    state.restore(saved['state'])
    return saved, apart


def loop_numerics(state, numerics):
    """The Numerics a loop reads: the one handed to it, else the state
    model's own (module docstring); two different objects are refused."""
    own = getattr(state, 'numerics', None)
    if numerics is None:
        return own
    if own is not None and own is not numerics and own != numerics:
        raise ValueError('the loop was handed a Numerics other than its state '
                         "model's: pass one object, once (the model's)")
    return numerics


def settled_tolerances(numerics):
    """(|dG| bar, max|dq| bar) under which a loop's G has settled
    (module docstring, Convergence): |dG| below max(loop_tol_energy,
    LOOP_SETTLED_SCF_FACTOR x the SCF's conv_tol) on two consecutive cycles
    with max|dq| below LOOP_SETTLED_Q_FACTOR x loop_tol_q."""
    loop = numerics.solvent
    return (max(loop.loop_tol_energy,
                LOOP_SETTLED_SCF_FACTOR * numerics.scf.conv_tol),
            LOOP_SETTLED_Q_FACTOR * loop.loop_tol_q)


@timing.loop_cycles
def equilibrate(state, field, slow=None, q0=None, numerics=None, log=None,
                checkpoint=None, stop=None, refreeze=False, settle=False):
    """The loop of the module docstring: G_eq of `state` in `field`, or with
    slow = (q_s, c_s) (slow_charges of another state) G_neq. q0: starting
    charges (default: the answer to the state's gas-phase density); required
    for a model whose first call freezes its surface (module docstring,
    "Frozen surfaces").
    numerics: a `src.Base.numerics.numerics.Numerics`, whose solvent section holds the
    loop's tolerances loop_tol_q, loop_tol_energy and its loop_max_cycle; None
    takes the state model's own (`loop_numerics`); with neither it is refused. checkpoint: a path (JSON, its arrays
    beside it) written after every cycle and resumed from when present
    (module docstring). stop: stop(cycle, q, q_new, r) -> bool, a criterion
    that ends the loop before its tolerances (module docstring, Stopping
    early); refused with checkpoint. refreeze: rebuild the model's surface
    where a cycle cannot read it (module docstring, A surface lost at one
    geometry). settle: also stop once G has settled,
    for a loop whose energy alone is taken (module docstring, Convergence);
    off by default, so a loop whose force or density is taken runs to its
    tolerances."""
    numerics = required_numerics(loop_numerics(state, numerics), 'the solvation loop')
    loop = numerics.solvent
    tol_q, tol_energy, max_cycle = (loop.loop_tol_q, loop.loop_tol_energy,
                                    loop.loop_max_cycle)
    settled_energy, settled_q = settled_tolerances(numerics)
    say = log or (lambda *a: None)
    if max_cycle < 1:
        raise ValueError(f'max_cycle={max_cycle}; the loop needs at least one cycle')
    require_field_lr(state, field)
    if stop is not None and checkpoint is not None:
        raise ValueError('a loop stopped by a criterion of its caller keeps no '
                         'checkpoint: its resumed cycles would not know where '
                         'it stopped; run it without one or without stop')
    if not settle and getattr(state, 'loop_density', 'relaxed') != 'relaxed':
        raise ValueError(
            f"solvent.loop_density={state.loop_density!r} on a loop whose force "
            'or charges may be taken (settle=False: a walk, a force, or a vertical '
            "whose charges seed a walk): the unrelaxed density makes G "
            "non-stationary in the charges; 'unrelaxed' serves energy-only "
            'loops alone (settle=True)')
    if not settle and getattr(state, 'loop_qp_branch', 'refit') != 'refit':
        raise ValueError(
            f"solvent.loop_qp_branch={state.loop_qp_branch!r} on a loop whose "
            'force or charges may be taken (settle=False: a walk, a force, or a '
            "vertical whose charges seed a walk): 'carried' serves energy-only "
            'loops alone (settle=True)')
    if checkpoint is not None and not all(hasattr(state, name) for name in (
            'checkpoint', 'restore', 'identity')):
        raise ValueError(f'{type(state).__name__} has no checkpoint() / restore() / '
                         'identity(): its loop cannot be resumed; run it without '
                         'checkpoint')

    def answer(dm):
        V = field.potential(dm)
        if slow is None:
            return field.charges(V, 'static'), V
        return slow[0] + field.charges(V, 'fast'), V

    if (q0 is None and field.nsites
            and getattr(state, 'freezes_on_first_call', False)):
        raise ValueError(
            f'{type(state).__name__} freezes its surface on its first call: '
            "start its loop from S0's equilibrium charges at this geometry "
            "(q0=, the S0 loop's q; SolvatedSurface(make_ground=)), not from "
            'no charges')
    identity = (None if checkpoint is None
                else _identity(state, field, slow, q0, tol_q, tol_energy))
    saved, slow_dq = ((None, None) if checkpoint is None
                      else _resume(checkpoint, state, identity))
    diis = _fresh_diis()
    # the gas-phase call, kept as the first cycle when its answer is zero
    pre = None
    if saved is None:
        if q0 is None:
            with timed_stage(None, 'solvation_state'):
                r = state(*field.operator(np.zeros(field.nsites)))
            if not np.isfinite(lockstep(r.energy)):
                return _stopped(r, np.zeros(field.nsites), [], 0)
            with timed_stage(None, 'solvation_charges'):
                q0 = answer(r.dm_eff)[0]
            pre = r
        q = lockstep(np.array(q0, float), check=True)
        history, G_old, steps, start = [], None, [], 1
        damped_at, reset = None, None
        # the cycle before's |dG|: a settled G is two consecutive small steps
        dG_before = None
    else:
        q, G_old = saved['q'], saved['G_old']
        # a checkpoint written before it was kept reads as no step yet
        dG_before = saved.get('dG_before')
        history, steps = list(saved['history']), list(saved['steps'])
        damped_at, reset = saved.get('damped_at'), saved.get('diis_reset')
        for k, (x, err) in enumerate(steps):
            if k == reset:
                diis = _fresh_diis()
            diis.update(x, xerr=err)
        start = history[-1][0] + 1
    dq, dG = (history[-1][2] if history else float('nan')), None
    last = None
    # the surfaces rebuilt and the flags raised before a resume
    events = [] if saved is None else list(saved.get('refreezes', []))
    own = [] if saved is None else list(saved.get('flags', []))
    if slow_dq is not None:
        text = (f'the loop resumed on slow charges max|dq| {slow_dq[0]:.3e} '
                f'(bar, its tol_q: {tol_q:.3e}) and constant {slow_dq[1]:.3e} Ha '
                f'(bar, its tol_energy: {tol_energy:.3e}) from its '
                'checkpoint\'s: the finished loop they come from was solved '
                'once more')
        if log is not None:
            log(text)
        flag('solvation_loop_resumed_on_nearby_slow_charges', text,
             SolvationResumedNearby, stacklevel=2, into=own)
    stalled_at = None
    for cycle in range(start, max_cycle + 1):
        timing.set_cycle(cycle)
        amb = []
        with measured_min_eig_amb(amb):
            if pre is not None and not np.any(q):
                # the gas-phase call was made at these charges: it is this cycle
                r = pre
            elif refreeze:
                with progress.where(f'loop cycle {cycle}'), \
                        timed_stage(None, 'solvation_state'):
                    r = _refreezing(state, field.operator(q), cycle, events, own)
                if r is None:
                    return _refreeze_failed(last, q, history, events, own, cycle)
                if events and events[-1]['cycle'] == cycle:
                    # G before the rebuild is on the other surface
                    G_old, dG_before = None, None
            else:
                with progress.where(f'loop cycle {cycle}'), \
                        timed_stage(None, 'solvation_state'):
                    r = state(*field.operator(q))
        pre = None
        with timed_stage(None, 'solvation_charges'):
            q_new, V = answer(r.dm_eff)
        q_new, V, dm_eff, E = lockstep((q_new, V, np.array(r.dm_eff), r.energy),
                                       check=True)
        r.dm_eff, r.energy = dm_eff, E
        if not np.isfinite(E):
            return _stopped(r, q, history, cycle, events, own)
        with timed_stage(None, 'solvation_charges'):
            pol = lockstep(polarization(field, q, slow))
        G = r.energy - pol
        dq = float(np.max(np.abs(q_new - q))) if q.size else 0.0
        dG = None if G_old is None else abs(G - G_old)
        history.append((cycle, G, dq, min(amb) if amb else None))
        say(f'solvation cycle {cycle}: G {G:.12f}  max|dq| {dq:.2e}'
            + ('' if dG is None else f'  |dG| {dG:.2e}'))
        # zero charges answered by zero charges: the fixed point, G exact
        fixed = not np.any(q) and not np.any(q_new)
        settled = (settle and dG is not None and dG_before is not None
                   and max(dG, dG_before) < settled_energy and dq < settled_q)
        met = fixed or settled or (dq < tol_q and dG is not None
                                   and dG < tol_energy)
        early = (not met and stop is not None
                 and bool(lockstep(bool(stop(cycle, q, q_new, r)))))
        if met or early:
            return LoopResult(energy=G, state_energy=r.energy,
                              polarization=pol, q=q, dm_eff=r.dm_eff,
                              info=r.info, history=history, converged=True,
                              stopped_early=early,
                              flags=list((r.info or {}).get('flags', [])) + own,
                              refreezes=events)
        last = (r, q, pol, G)
        G_old, dG_before = G, dG
        since = max(events[-1]['cycle'] if events else 0, damped_at or 0)
        stalled_at = (loop_stalled(history, since, loop)
                      or loop_diverging(history, since))
        if stalled_at is not None and damped_at is None and q.size:
            # DIIS stalls: the loop goes on from here on damped steps in a
            # fresh DIIS (module docstring)
            damped_at, reset, diis = cycle, len(steps), _fresh_diis()
            flag('solvation_loop_damped', f'the solvation loop stalled under DIIS '
                 f'at cycle {cycle} ({stalled_at}); it goes on with damped steps '
                 f'(mixing {SOLVATION_LOOP_DAMPING}) in a fresh DIIS to its cap '
                 f'of {max_cycle}',
                 SolvationNotConverged, into=own)
            say(f'solvation loop damped from cycle {cycle}: {stalled_at}')
            stalled_at = None
        if stalled_at is not None:
            break
        if q.size:
            # every step, not the last DIIS space: replayed alone they sit in
            # other slots of DIIS's ring and the extrapolation's bits move
            x = q_new if damped_at is None else q + SOLVATION_LOOP_DAMPING * (q_new - q)
            steps.append((x, q_new - q))
            q = diis.update(x, xerr=q_new - q)
        else:
            q = q_new
        if checkpoint is not None and is_root():
            write_record(checkpoint, dict(
                format=CHECKPOINT_FORMAT, identity=identity, q=q, G_old=G_old,
                dG_before=dG_before, history=history, steps=steps, damped_at=damped_at,
                diis_reset=reset, refreezes=events, flags=own,
                state=state.checkpoint()))
    if last is None:
        # resumed from a checkpoint already at max_cycle: its charges, solved once
        r = state(*field.operator(q))
        r.dm_eff, r.energy = lockstep((np.array(r.dm_eff), r.energy), check=True)
        pol = lockstep(polarization(field, q, slow))
        last = (r, q, pol, r.energy - pol)
    r, q, pol, G = last
    dG_txt = float('nan') if dG is None else dG
    ran = history[-1][0] if history else max_cycle
    text = (f'the solvation loop did not converge in {ran} cycles'
            + ('' if stalled_at is None else f' of its {max_cycle}')
            + f': last max|dq| {dq:.2e} (tol_q {tol_q:.0e}), |dG| '
            f'{dG_txt:.2e} Ha (tol_energy {tol_energy:.0e}); its last cycle '
            f'is returned')
    flags = list((r.info or {}).get('flags', [])) + own
    if stalled_at is not None:
        say(f'solvation loop stopped: {stalled_at}')
        flag('solvation_loop_cycling', f'the solvation loop cycles or stays '
             f'flat, stopped at cycle {ran} before its cap of {max_cycle}: '
             f'{stalled_at}', SolvationNotConverged, into=flags)
    flag('solvation_loop_not_converged', text, SolvationNotConverged, into=flags)
    return LoopResult(energy=G, state_energy=r.energy, polarization=pol, q=q,
                      dm_eff=r.dm_eff, info=r.info, history=history,
                      converged=False, stopped_early=False, flags=flags,
                      refreezes=events)


def _fresh_diis():
    diis = lib.diis.DIIS()
    diis.space = SOLVATION_LOOP_DIIS_SPACE
    return diis


def loop_diverging(history, since=0):
    """Why a loop diverges under DIIS, or None: over its last three cycles
    after cycle `since` (history [(cycle, G, max|dq|)]) max|dq| rose twice in
    a row, to above SOLVATION_LOOP_DIVERGENCE_Q (module docstring). Rises at
    the noise floor or along a soft direction stay below it."""
    h = [x for x in history if x[0] > since]
    if len(h) < 3:
        return None
    a, b, c = (x[2] for x in h[-3:])
    if not (c > b > a and c > SOLVATION_LOOP_DIVERGENCE_Q):
        return None
    return (f'max|dq| rose over cycles {h[-3][0]}-{h[-1][0]}: '
            f'{a:.2e}, {b:.2e}, {c:.2e}')


def loop_stalled(history, since=0, loop=None, n=SOLVATION_LOOP_STALL_CYCLES):
    """Why a loop cannot converge inside its cap, or None. Over its last `n`
    cycles after cycle `since` (its surface last rebuilt there) the smallest
    max|dq| falls at a rate r per cycle against the smallest one before them
    (history [(cycle, G, max|dq|)]): a loop with r >= 1 repeats a pattern or
    stays flat; one with r < 1 whose max|dq| would reach the loop's
    loop_tol_q only after its loop_max_cycle at that rate creeps past its
    cap (loop: the Numerics' solvent section; None judges the fall alone). Either way it would run a
    GW-BSE evaluation a cycle for nothing. A loop already below tol_q, or
    one that reaches it inside the cap at its own rate, however slowly, goes
    on."""
    tol_q = None if loop is None else loop.loop_tol_q
    max_cycle = None if loop is None else loop.loop_max_cycle
    h = [x for x in history if x[0] > since]
    if len(h) <= n:
        return None
    before = min(x[2] for x in h[:-n])
    window = [x[2] for x in h[-n:]]
    now = min(window)
    if tol_q is not None and now < tol_q:
        return None
    shown = ', '.join(f'{d:.2e}' for d in window)
    span = f'cycles {h[-n][0]}-{h[-1][0]}'
    if not before > 0 or now >= before:
        return (f'over {span} max|dq| did not fall (smallest {now:.2e}, '
                f'before them {before:.2e}): {shown}')
    rate = (now / before) ** (1.0 / n)
    if tol_q is None or max_cycle is None:
        return None
    need = int(np.ceil(np.log(tol_q / now) / np.log(rate)))
    left = int(max_cycle) - int(h[-1][0])
    if need <= left:
        return None
    return (f'over {span} max|dq| fell {rate:.3f} a cycle to {now:.2e}: '
            f'{need} more cycles to tol_q {tol_q:.0e}, its cap leaves {left}: '
            f'{shown}')


#: The failures of a state model's evaluation the loop answers, or its caller
#: does: one outcome on every rank (`mpi_grid.agreed`).
STATE_FAILURES = (StepFailed, UnrepresentedOrbitals, ArithmeticError,
                  np.linalg.LinAlgError)


def _refreezing(state, operator, cycle, events, own):
    """The state's answer in `operator`, its surface rebuilt here first when
    it raises `StepFailed` and the model knows the event (module docstring,
    A surface lost at one geometry); None when the model could not rebuild
    it or the rebuilt one raised again, the event in `events` and its flag in
    `own` either way."""
    try:
        with convention_events_handled():
            return agreed(state, *operator, events=STATE_FAILURES)
    except StepFailed as exc:
        rebuild = getattr(state, 'refreeze_here', None)
        event = None if rebuild is None else agreed(
            rebuild, exc, events=STATE_FAILURES)
        if event is None:
            raise
        lost = f'{type(exc).__name__}: {exc}'
        events.append(dict(event, cycle=int(cycle), lost=lost))
    if not events[-1]['refrozen']:
        return None
    try:
        with convention_events_handled():
            r = agreed(state, *operator, events=STATE_FAILURES)
    except (StepFailed, UnrepresentedOrbitals) as again:
        events[-1].update(refrozen=False,
                          failed=f'{type(again).__name__}: {again}')
        return None
    flag('solvation_loop_refrozen',
         f'the state model rebuilt its surface at cycle {cycle} of the '
         f'solvation loop, at these nuclei in the charges of that cycle, '
         f'and the loop went on there ({events[-1]["lost"]})',
         SolvationRefrozen, stacklevel=3, into=own)
    return r


def _refreeze_failed(last, q, history, events, own, cycle):
    """The LoopResult of a loop whose model could not rebuild its surface at
    cycle `cycle` (module docstring): its last cycle, else NaN."""
    event = events[-1]
    text = (f'the solvation loop stopped at cycle {cycle}: the state model '
            f'could not read its surface there and '
            + (f'the surface rebuilt there raised again ({event["failed"]})'
               if 'failed' in event else
               f'could not rebuild it ({event.get("reason", "")})')
            + f'; {event["lost"]}. '
            + ('Its last cycle is returned, not converged' if last is not None
               else 'G is NaN'))
    if last is None:
        flags = list(own)
        flag('solvation_loop_refreeze_failed', text, SolvationRefrozen,
             stacklevel=3, into=flags)
        return LoopResult(energy=np.nan, state_energy=np.nan,
                          polarization=np.nan, q=q, dm_eff=None, info=None,
                          history=history, converged=False,
                          stopped_early=False, flags=flags, refreezes=events)
    r, q_last, pol, G = last
    flags = list((r.info or {}).get('flags', [])) + own
    flag('solvation_loop_refreeze_failed', text, SolvationRefrozen,
         stacklevel=3, into=flags)
    return LoopResult(energy=G, state_energy=r.energy, polarization=pol,
                      q=q_last, dm_eff=r.dm_eff, info=r.info, history=history,
                      converged=False, stopped_early=False, flags=flags,
                      refreezes=events)


def equilibrate_starts(make_state, field, starts=None, slow=None, q0=None,
                       numerics=None, log=None, refreeze=False, settle=False,
                       checkpoint=None):
    """The loop of `equilibrate` from several starts (module docstring,
    Several starts): make_state() -> a fresh state model; q0 the default start
    (None: the gas-phase answer); starts {name: charges}, more starts (None
    entries and a size other than the cavity's are skipped). With the
    Numerics' solvent.loop_multi_start off, or no named start, the plain loop
    of one model. Otherwise one loop per start, the converged one of lowest G
    kept (the lowest finite G where none converged), its LoopResult carrying
    `starts` (every start's {'start', 'G', 'cycles', 'converged', 'flags'}),
    `start` (the kept one's name) and `model` (its state model); a spread of
    the converged G above loop_start_spread warns and adds
    'solvation_starts_disagree' to its flags. refreeze, settle:
    `equilibrate`'s, for every start. checkpoint: a path, the plain loop's
    checkpoint, and with several starts each start's loop keeps its own
    beside it (`start_checkpoint`), so a relaunch resumes the start it
    stopped in and reruns none it finished."""
    first = make_state()
    numerics = loop_numerics(first, numerics)
    loop = required_numerics(numerics, 'the solvation loop').solvent
    named = {k: np.asarray(v, float) for k, v in (starts or {}).items()
             if v is not None and np.size(v) == field.nsites and field.nsites}
    if not loop.loop_multi_start or not named:
        return equilibrate(first, field, slow=slow, q0=q0, numerics=numerics,
                           log=log, refreeze=refreeze, settle=settle,
                           **_kept(checkpoint))
    say = log or (lambda *a: None)
    runs = []
    for i, (name, q) in enumerate([('default', q0)] + sorted(named.items())):
        model = first if i == 0 else make_state()
        say(f'solvation loop from start {name!r}')
        r = equilibrate(model, field, slow=slow, q0=q, numerics=numerics, log=log,
                        refreeze=refreeze, settle=settle,
                        **_kept(start_checkpoint(checkpoint, name)))
        runs.append((name, r, model))
    seen = [dict(start=name, G=float(r.energy), cycles=len(r.history),
                 converged=bool(r.converged),
                 flags=sorted({f['flag'] for f in r.flags}))
            for name, r, _ in runs]
    good = [x for x in runs if x[1].converged and np.isfinite(x[1].energy)]
    pool = good or [x for x in runs if np.isfinite(x[1].energy)] or runs[:1]
    # the first of equal G: the default start where every start agrees
    name, r, model = min(pool, key=lambda x: (x[1].energy if np.isfinite(x[1].energy)
                                              else np.inf))
    r.starts, r.start, r.model = seen, name, model
    # the default start's first cycle, in q0's charges (`vertical_energies`)
    r.first_default = _first_g(runs[0][1])
    if len(good) > 1:
        G = [x[1].energy for x in good]
        spread = float(max(G) - min(G))
        if spread > loop.loop_start_spread:
            text = (f'the solvation loop converged to different G from its starts '
                    f'({", ".join(f"{x[0]} {x[1].energy:.10f}" for x in good)} Ha; '
                    f'spread {spread:.2e} > loop_start_spread '
                    f'{loop.loop_start_spread:.0e}): two self-consistent solutions; '
                    f'the lowest ({name!r}) is kept')
            flags = list(r.flags)
            flag('solvation_starts_disagree', text, SolvationStartsDisagree,
                 into=flags)
            r.flags = flags
    return r


def on_other_solution(loop, spread, than='default'):
    """Whether the loop kept from several starts (`equilibrate_starts`)
    converged to another solution than the start `than` leads to: another
    start was kept, and the loop from `than` did not converge or lies more
    than `spread` (Ha, the Numerics' loop_start_spread) above it. Of two
    loops that reach one solution the jitter of their G picks the kept one,
    so its name alone says nothing. False for a loop of one start."""
    if getattr(loop, 'start', None) in (None, than) or not loop.converged:
        return False
    other, = (s for s in loop.starts if s['start'] == than)
    return bool(not other['converged']
                or other['G'] - loop.energy > spread)


def _kept(path):
    """The checkpoint keyword where there is a path: a loop without one is
    called as before (its stand-ins in tests take no such keyword)."""
    return {} if path is None else {'checkpoint': path}


def start_checkpoint(path, name):
    """The checkpoint of the loop from start `name` of a loop with several
    starts whose checkpoint is `path` (`equilibrate_starts`): '<stem>_<name>'
    beside it; None without one."""
    if path is None:
        return None
    stem, ext = os.path.splitext(str(path))
    return f'{stem}_{name}{ext or ".json"}'


def _state_failed(exc, q, what):
    """The NaN LoopResult of a loop that could not run on: its state model
    raised `exc` (a `StepFailed`; None: the loop it needs failed before it),
    warned about and flagged 'solvation_loop_state_failed' (module
    docstring, Vertical energies)."""
    text = (f'{what} did not run to the end: '
            + ('its state model failed' + f' ({type(exc).__name__}: {exc})'
               if exc is not None else 'it needs a loop that failed')
            + '; its G is NaN')
    flags = []
    flag('solvation_loop_state_failed', text, SolvationNotConverged,
         stacklevel=3, into=flags)
    return LoopResult(energy=np.nan, state_energy=np.nan, polarization=np.nan,
                      q=q, dm_eff=None, info={}, history=[], converged=False,
                      stopped_early=False, flags=flags, refreezes=[])


def _stopped(r, q, history, cycle, events=(), own=()):
    """The NaN LoopResult of a state model that returned no number at cycle
    `cycle` (module docstring); events/own: the loop's refreezes and their
    flags before it."""
    text = (f'the solvation loop stopped at cycle {cycle}: the state model '
            'returned no number (NaN energy); G is NaN')
    flags = list((r.info or {}).get('flags', [])) + list(own)
    flag('solvation_loop_stopped', text, SolvationNotConverged, stacklevel=3,
         into=flags)
    return LoopResult(energy=np.nan, state_energy=np.nan, polarization=np.nan,
                      q=q, dm_eff=r.dm_eff, info=r.info, history=history,
                      converged=False, stopped_early=False, flags=flags,
                      refreezes=list(events))


class HeldOperator:
    """`model` with the fixed AO operator `dh` added to every call's (and
    force's) operator, its own nuclear derivative none: a ground state
    perturbed for `loop_response_by_difference`. Everything else is the
    model's."""

    def __init__(self, model, dh):
        self.model, self.dh = model, np.asarray(dh, float)

    def __call__(self, h, e):
        return self.model(np.asarray(h, float) + self.dh, e)

    def force(self, h, e):
        return self.model.force(np.asarray(h, float) + self.dh, e)

    def __getattr__(self, name):
        return getattr(self.model, name)


def loop_response_by_difference(make_model, h, field, d0, numerics):
    """Tr[h dD_0/dR] (natm, 3) of a ground state's equilibrium loop in
    `field` for a fixed AO operator h: what `force_neq` reads as
    `ground.loop_response`, for any ground-state model whose loop has a
    force (state(h, e), state.force(h, e)) and no analytic response of its
    relaxed density (E_HF + E_c^dRPA, MP2). dG_eq/dlambda = Tr[h D_0] with
    lambda h added to the core Hamiltonian (G_eq is stationary in q), so
    Tr[h dD_0/dR] is the lambda derivative of the force of G_eq: the
    five-point difference over loops at +-lambda and +-2 lambda, h held as a
    matrix (its own derivative is none), lambda such that max |lambda h| is
    LOOP_RESPONSE_FIELD_STEP. make_model() -> a fresh model of the same
    surface at these nuclei (warm-started as its caller chooses); d0: the
    converged loop's relaxed density, whose equilibrium charges start each
    loop. A loop that does not converge is warned about and flagged
    ('loop_response_not_converged') and the difference taken there. Four
    loops and four forces of the ground state."""
    h = np.asarray(h, float)
    size = float(np.abs(h).max())
    first = make_model()
    if size == 0.0:
        return np.zeros((first.mol.natm, 3))
    lam = LOOP_RESPONSE_FIELD_STEP / size
    q0 = field.charges(field.potential(d0), 'static')
    forces = {}
    for k in (2, 1, -1, -2):
        model = HeldOperator(first if k == 2 else make_model(), k * lam * h)
        r = equilibrate(model, field, q0=q0, numerics=numerics)
        if not r.converged:
            flag('loop_response_not_converged',
                 f'a loop of the ground state\'s loop response (lambda '
                 f'{k * lam:+.1e}) did not converge: the difference is taken '
                 'on its last cycle', SolvationNotConverged)
        forces[k] = force(model, field, r)
    return lockstep((8.0 * (forces[1] - forces[-1])
                     - (forces[2] - forces[-2])) / (12.0 * lam))


def vertical_energies(make_ground, make_state, field, starts=None,
                      make_partner=None, settle=True, make_neq_state=None,
                      checkpoint_of=None, **loop_kw):
    """Absorption and emission of one state at one geometry (module
    docstring). make_ground() / make_state() -> fresh state models (each loop
    warm-starts its own). Returns the four loops, their G, the two vertical
    energies (Hartree), whether every loop converged and, by loop, the names
    of the flags each carries (none for a clean run). Both loops of the
    state start from S0's equilibrium charges (module docstring, "Frozen
    surfaces"); with the Numerics' solvent.loop_multi_start the equilibrium
    loop of the state also starts from each of `starts` ({name: charges})
    and, with make_partner() -> another state's fresh model and no 'partner'
    in `starts`, from that state's equilibrium charges here, its loop run
    from S0's (`equilibrate_starts`); `starts` in the result then holds every
    start of that loop ({'eq_state': [...]}) and `partner_q` the partner's
    charges. The state's loops rebuild a surface they cannot read at these
    nuclei (`equilibrate`'s refreeze, module docstring); `refreezes` holds
    each such loop's events by loop. Only energies are taken from these
    loops, so each stops once its G has settled (`equilibrate`'s settle,
    module docstring, Convergence); settle=False runs them to the
    tolerances, for a caller whose walk starts from their charges.
    make_neq_state() -> the model of the non-equilibrium loop (default
    make_state): a caller whose models share a surface that the equilibrium
    loop may rebuild in the state's own charges hands one on the surface
    frozen in S0's (`photophysics.state_specific.vertical`). Both loops'
    first cycles stand in S0's equilibrium charges; their G differing by more
    than VERTICAL_LOOPS_START_AGREE means the two loops stand on different
    surfaces, warned and flagged 'vertical_loops_start_apart' on the
    non-equilibrium loop. checkpoint_of(loop) -> a path or None: each loop's
    checkpoint by its name (VERTICAL_LOOPS), so a relaunch resumes the loop
    it stopped in and solves each finished one once more in its converged
    charges, not from its first cycle (`equilibrate`'s checkpoint; the
    equilibrium loop of the state keeps one per start)."""
    path = checkpoint_of or (lambda loop: None)
    m0 = make_ground()
    g0 = equilibrate(m0, field, settle=settle, **_kept(path('eq_ground')),
                     **loop_kw)
    starts = dict(starts or {})
    numerics = loop_numerics(m0, loop_kw.get('numerics'))
    multi = required_numerics(numerics, 'the solvation loop').solvent.loop_multi_start
    partner_q = starts.get('partner')
    if multi and field.nsites and make_partner is not None and partner_q is None:
        partner_q = equilibrate(make_partner(), field, q0=g0.q, refreeze=True,
                                settle=settle, **_kept(path('partner')),
                                **loop_kw).q
        starts['partner'] = partner_q
    try:
        gx = equilibrate_starts(make_state, field, starts, q0=g0.q,
                                refreeze=True, settle=settle,
                                **_kept(path('eq_state')), **loop_kw)
    except StepFailed as exc:
        # the state broke in a cycle of its own equilibrium loop (an
        # imaginary Casida root, a lost quasiparticle root): the emission is
        # lost, the absorption, in S0's charges, still stands
        gx = _state_failed(exc, g0.q, 'the equilibrium loop of the state')
    neq_x = equilibrate((make_neq_state or make_state)(), field,
                        slow=slow_charges(field, g0.dm_eff),
                        q0=g0.q, refreeze=True, settle=settle,
                        **_kept(path('neq_state')), **loop_kw)
    _require_one_start(gx, neq_x)
    if np.isfinite(gx.energy):
        neq_0 = equilibrate(make_ground(), field,
                            slow=slow_charges(field, gx.dm_eff), settle=settle,
                            **_kept(path('neq_ground')), **loop_kw)
    else:
        neq_0 = _state_failed(None, g0.q, "the ground state's loop in the "
                              "state's slow charges, which has none")
    loops = dict(eq_ground=g0, eq_state=gx, neq_state=neq_x, neq_ground=neq_0)
    out = dict(loops=loops, G={k: v.energy for k, v in loops.items()},
               absorption=neq_x.energy - g0.energy,
               emission=gx.energy - neq_0.energy,
               converged=all(v.converged for v in loops.values()),
               # the names of each loop's flags (LoopResult.flags): the
               # caveats the two vertical energies are built on
               flags={k: sorted({f['flag'] for f in v.flags})
                      for k, v in loops.items() if v.flags},
               refreezes={k: v.refreezes for k, v in loops.items()
                          if v.refreezes})
    if getattr(gx, 'starts', None) is not None:
        out.update(starts={'eq_state': gx.starts}, partner_q=partner_q)
    return out


#: The loops of `vertical_energies`, the names its checkpoint_of is asked for.
VERTICAL_LOOPS = ('eq_ground', 'partner', 'eq_state', 'neq_state', 'neq_ground')


def _first_g(r):
    """G of a loop's first cycle, None for a loop with none."""
    history = getattr(r, 'history', None) or []
    return float(history[0][1]) if history else None


def _require_one_start(gx, neq_x):
    """Warn and flag 'vertical_loops_start_apart' on `neq_x` where the
    first cycle of the non-equilibrium loop of the state and that of its
    equilibrium loop from S0's equilibrium charges (the default start), both
    in those charges, differ by more than VERTICAL_LOOPS_START_AGREE: the two
    loops do not stand on one surface (`vertical_energies`)."""
    eq = getattr(gx, 'first_default', None)
    if eq is None and getattr(gx, 'starts', None) is None:
        eq = _first_g(gx)
    neq = _first_g(neq_x)
    if eq is None or neq is None or not (np.isfinite(eq) and np.isfinite(neq)):
        return
    if abs(neq - eq) <= VERTICAL_LOOPS_START_AGREE:
        return
    flags = list(neq_x.flags)
    flag('vertical_loops_start_apart',
         f'the non-equilibrium loop of the state starts at G {neq:.10f} Ha, its '
         f'equilibrium loop at {eq:.10f} Ha, in the same charges (S0\'s '
         f'equilibrium ones): {abs(neq - eq):.2e} Ha apart, above '
         f'VERTICAL_LOOPS_START_AGREE {VERTICAL_LOOPS_START_AGREE:.0e}; the two '
         f'loops stand on different surfaces and the absorption and emission '
         f'are not taken on one', SolvationRefrozen, into=flags)
    neq_x.flags = flags


@timing.clocked('solvation_force')
def force(state, field, result, flags=None):
    """dG_eq/dR (natm, 3) at an equilibrium loop `result` (module docstring):
    state.force(h, e) -> (F, info with dm_eff and lr [(w, rho_t)], and
    optionally the force's own flags, which are appended to `flags`). A loop
    that did not converge is warned about again (SolvationNotConverged) and
    its force taken at its last cycle: G is stationary only to the loop's
    residual there. A loop that stopped on a NaN state (`_stopped`) has a NaN
    force, with no solve."""
    if not np.isfinite(result.energy):
        return np.full((state.mol.natm, 3), np.nan)
    if not result.converged:
        flag('solvation_force_on_unconverged_loop',
             'the force of G_eq is taken on a solvation loop that did '
             'not converge (its last cycle)', SolvationNotConverged, into=flags)
    require_field_lr(state, field)
    F, info = state.force(*field.operator(result.q))
    if flags is not None:
        flags.extend(info.get('flags', []))
    F = F + field.force(info['dm_eff'])
    for w, rho_t in info.get('lr', ()):
        F = F + w * field.transition_force(rho_t)
    return lockstep(np.array(F), check=True)


def force_held_slow(state, field, result, q_s, flags=None, self_energy=True):
    """dG_fast/dR (natm, 3) on a loop `result` of the state in the slow
    charges q_s held at fixed values (module docstring, Held slow charges);
    flags and an unconverged or stopped loop as for `force`.

    self_energy: False leaves out the charges' own term, which reads the
    cavity and q_s alone. A site's share of it goes as q^2 over its switching
    function, so where a held site nears the edge of its atom's sphere it
    varies on the scale of the distance to that edge and no finite difference
    resolves it; its second derivative is
    `pcm_second_derivatives.HeldSlowCurvature.slow_self`."""
    if not np.isfinite(result.energy):
        return np.full((state.mol.natm, 3), np.nan)
    if not result.converged:
        flag('solvation_force_on_unconverged_loop',
             'the force in held slow charges is taken on a solvation loop '
             'that did not converge (its last cycle)', SolvationNotConverged,
             into=flags)
    require_field_lr(state, field)
    q_s = np.asarray(q_s, float)
    F, info = state.force(*field.operator(result.q))
    if flags is not None:
        flags.extend(info.get('flags', []))
    F = (F + field.force(info['dm_eff'], 'fast')
         + field.charge_force(info['dm_eff'], q_s))
    if self_energy and np.any(q_s):
        u = _slow_potential(field, q_s)
        F = F + 0.5 * (field.response_force(u, u, 'static')
                       - field.response_force(u, u, 'fast'))
    for w, rho_t in info.get('lr', ()):
        F = F + w * field.transition_force(rho_t)
    return lockstep(np.array(F), check=True)


def _timed_loop_response(ground, h, field, numerics):
    """`ground.loop_response`, clocked as 'solvation_response'."""
    with timed_stage(None, 'solvation_response'):
        return ground.loop_response(h, field, numerics)


@timing.clocked('solvation_force')
def force_neq(state, ground, field, result, ground_result, flags=None,
              numerics=None):
    """dG_neq(X | S0)/dR (natm, 3) on a loop `result` of the state in the
    slow charges of the ground state's equilibrium loop `ground_result`
    (`slow_charges` of its relaxed density), both at this geometry (module
    docstring). ground.loop_response(h, field, numerics) -> (natm, 3)
    Tr[h dD_0/dR] of the ground state's loop, its Z-vector solved on the
    loop's Numerics (`loop_numerics`: `numerics`, else the state model's);
    flags as for `force`."""
    for r in (result, ground_result):
        if not np.isfinite(r.energy):
            return np.full((state.mol.natm, 3), np.nan)
        if not r.converged:
            flag('solvation_force_on_unconverged_loop',
                 'the force of G_neq is taken on a solvation loop that '
                 'did not converge (its last cycle)', SolvationNotConverged,
                 into=flags)
    require_field_lr(state, field)
    d0 = np.asarray(ground_result.dm_eff, float)
    q_s = slow_charges(field, d0)[0]
    F, info = state.force(*field.operator(result.q))
    if flags is not None:
        flags.extend(info.get('flags', []))
    dx = np.asarray(info['dm_eff'], float)
    lam = field.electronic_potential(dx - d0)
    mu = field.charges(lam, 'static') - field.charges(lam, 'fast')
    v0 = field.potential(d0)
    F = (F + field.force(dx, 'fast') + field.charge_force(dx, q_s)
         + field.force(d0, 'static') - field.force(d0, 'fast')
         - field.charge_force(d0, q_s)
         + field.response_force(lam, v0, 'static')
         - field.response_force(lam, v0, 'fast')
         + field.charge_force(d0, mu)
         + _timed_loop_response(ground, field.operator(mu)[0], field,
                                loop_numerics(state, numerics)))
    for w, rho_t in info.get('lr', ()):
        F = F + w * field.transition_force(rho_t)
    return lockstep(np.array(F), check=True)
