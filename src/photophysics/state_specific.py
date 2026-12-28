"""The GW-BSE states of the self-consistent state-specific solvation loop
(scheme B), as the photophysics stages build them, one surface per state, and
the vertical energies of one state at one geometry, which the stages and the
ADC(2) driver `solvated` take on their own states.

    make_state = gwbse_states(make_scf, numerics, bse_tda)  # or with
                                        # roots=, build_chain=
    build = make_state('singlet')       # one surface
    model = build(mol, field)           # the first model, its chain built
                                        # on its first call
    model = build(mol2, field2)         # the same chain at other nuclei

    r = vertical(make_field, make_state, 'singlet', mol, loop_kw)

`make_state(kind)` ('S0', 'singlet' or 'triplet') returns `build(mol,
field)`, the state model of `src.gradients.gwbse.state_model` at `mol` in the
medium `field` (`src.environments.reaction_field`): the reference for 'S0'
(on E_ref it freezes nothing; on the dRPA ground state, `ground` 'rpa', its
first model's ground chain is the surface and moves with it), and with the
kind 'reference' always on E_ref, else the root `roots[kind]` of the spin (zero-based,
the lowest by default), on the chain `build_chain` builds where it is given
(`GWBSEState`). Each call of
`make_state` is one surface (for 'S0' too: every model's ISDF-K fit on the
frames of its first geometry, `state_models.SurfaceFrames`): its first model builds the chain on its first
evaluation and every later model is that one moved (`GWBSEState.at`), so a
walk (`src.gradients.solvated_surface.SolvatedSurface`) stays on the
conventions frozen at its first geometry. A singlet carries the
linear-response term of the field's `transition_environment()` (unless
`lr=False`: the bare-exchange arm), a triplet none.

`vertical` takes the absorption and emission of one state at one geometry
(`solvation_loop.vertical_energies`): both loops of the state stand on one
surface, built and frozen there, so each vertical energy's model is a chain
of its own geometry. Its result holds the medium (`field`) and the model of
each loop (`models`: 'eq_ground', 'eq_state', 'neq_state', 'neq_ground'),
whose mean field is the one converged in that loop's last charges (None for
'neq_ground' where the state broke in its equilibrium loop: the emission is
NaN and flagged, the absorption stands); `ground` and `state` are the first
two (the state's holds the chain).

`in_slow_charges` takes another root's loop in the slow charges of a
state's equilibrium (T2 and T3 at the T1 minimum, `src.photophysics.stages`).

`walk_vs_vertical` compares G_eq of a state at a walk's minimum, on the
walk's surface, with the vertical's there, and flags a difference above its
bar.
"""
from src.Base.numerical_flags import flag
from src.Base.step_failed import StepFailed
from src.Base.numerics.constants import (HARTREE_TO_MEV, REFREEZE_TOL_MEV,
                                         WALK_VERTICAL_G_FLAG_FACTOR)
from src.environments import solvation_loop as sl
from src.gradients.gwbse.conventions import ConventionsLost
from src.gradients.gwbse.state_model import GWBSEState
from src.gradients.state_models import SurfaceFrames


def gwbse_states(make_scf, numerics, bse_tda, roots=None, build_chain=None,
                 lr=True, absorbed=None, ground='dft', transitions=None):
    """make_state(kind, check_roots=False) of GW-BSE (module docstring): each
    call is one surface, its first model built at the first geometry and moved
    to every later one; check_roots: that surface picks its root by index at
    a vertical and checks in the first cycle it solves that its Tamm-Dancoff
    roots are the lowest (`GWBSEState.vertical`).
    make_scf(mol): the reference's configured, unconverged mean
    field; numerics: the one `Numerics` every model holds; bse_tda: the
    Tamm-Dancoff kernel; roots: {'singlet': k, 'triplet': k}, the zero-based
    root of each spin (None: the lowest); build_chain: the chain's builder
    (`GWBSEState`), None for its own; lr: whether a singlet carries the
    linear-response term (False: the bare-exchange arm, the medium in the
    loop alone); absorbed: {kind: orbital groups} the first model of that
    kind takes in (`GWBSEState`'s absorbed), the groups a vertical's loops
    rebuilt its surface with at the same geometry; ground: E_0 under every
    state (`state_model.GROUND_STATES`), on a dRPA ground state 'rpa' also
    the reference's surface its first model's ground chain, moved to every
    later geometry. transitions: {kind: ((k, l, w), ...)}, a named transition
    as `state_model.parse_transition` reads it from the command line and the
    declaration holds it, the root of that kind chosen by its
    character at the first evaluation instead of by `roots`
    (`GWBSEState`'s transition)."""
    roots = dict({'singlet': 0, 'triplet': 0}, **(roots or {}))
    transitions = dict(transitions or {})
    absorbed = dict(absorbed or {})

    def make_state(kind, check_roots=False):
        first = []
        own = 'dft' if kind == 'reference' else ground
        # the reference's surface: its mean field's conventions (an ISDF-K
        # fit's frames) those of its first geometry
        frames = SurfaceFrames()

        def build(m, field):
            if kind in ('S0', 'reference'):
                if own == 'rpa' and first:
                    return first[0].at(m, make_scf)
                model = GWBSEState(m, make_scf, numerics=numerics,
                                   scf_frames=frames, ground=own,
                                   # the builder of its ground chain; an E_ref
                                   # reference builds none
                                   build_chain=(build_chain if own == 'rpa'
                                                else None))
                if own == 'rpa':
                    first.append(model)
                return model
            env = (field.transition_environment() if kind == 'singlet' and lr
                   else None)
            if first:
                return first[0].at(m, make_scf, env)
            first.append(GWBSEState(m, make_scf, kind, roots[kind],
                                    bse_tda=bse_tda, lr_environment=env,
                                    numerics=numerics, build_chain=build_chain,
                                    absorbed=absorbed.get(kind, ()),
                                    ground=ground,
                                    transition=transitions.get(kind)))
            first[0].vertical = check_roots
            return first[0]
        return build
    return make_state


def vertical(make_field, make_state, kind, m, loop_kw, starts=None, partner=None,
             settle=True, checkpoint_of=None, check_roots=False):
    """Vertical S0 -> kind energies of m in the slow charges of S0 (and the reverse).
    Both loops of the state stand on one surface: its second model is the first's moved
    to the same nuclei (a GW-BSE chain is built and its conventions frozen once), unless
    the equilibrium loop rebuilt that surface in the state's own charges (its model's
    `rebuilds`): then the non-equilibrium loop takes a surface of its own, frozen in its
    first charges, S0's equilibrium ones, where the equilibrium loop's first one was.
    The result holds the medium and the first model of each (module docstring), and in
    `followed_root` each state loop's [root asked for, root followed at its end]
    (`_followed`).
    starts ({name: charges at m}) and partner (another kind, whose equilibrium
    loop at m gives a start where `starts` holds no 'partner'): the equilibrium
    loop's further starts where the Numerics asks for several
    (`solvation_loop.vertical_energies`, as is settle). checkpoint_of(name)
    -> a path or None: each loop's checkpoint, named '<kind>.<loop>'
    (`solvation_loop.VERTICAL_LOOPS`), so a relaunch resumes the loops
    (`solvation_loop.vertical_energies`). check_roots: each surface built for
    the state checks its first cycle's roots (`gwbse_states`)."""
    f = make_field(m)
    checked = {'check_roots': True} if check_roots else {}
    build = make_state(kind, **checked)
    held = {'ground': [], 'state': []}

    def ground():
        held['ground'].append(make_state('S0')(m, f))
        return held['ground'][-1]

    def state():
        held['state'].append(build(m, f))
        if len(held['state']) == 1:
            # the root asked for, before any loop moves the model's
            held['root'] = getattr(held['state'][0], 'state', None)
        return held['state'][-1]
    def neq_state():
        # the equilibrium loop's model rebuilt the shared surface in the
        # state's own charges (`GWBSEState.refreeze_here`): a model moved
        # from it would start the non-equilibrium loop there; a surface of
        # its own freezes in that loop's first charges, S0's, as the
        # equilibrium loop's first surface did
        eq = held['state'][0] if held['state'] else None
        if getattr(eq, 'rebuilds', 0):
            held['state'].append(make_state(kind, **checked)(m, f))
            return held['state'][-1]
        return state()
    make_partner = (None if partner is None
                    else (lambda: make_state(partner)(m, f)))
    kept = ({} if checkpoint_of is None else
            {'checkpoint_of': lambda loop: checkpoint_of(f'{kind}.{loop}')})
    r = sl.vertical_energies(ground, state, f, starts=starts,
                             make_partner=make_partner, settle=settle,
                             make_neq_state=neq_state, **kept, **loop_kw)
    # the loops run in the order eq_ground, eq_state (one model per start),
    # neq_state, neq_ground; the equilibrium's model is the start kept. A state
    # that broke in its equilibrium loop has no emission: its ground loop in
    # the state's slow charges never ran and has no model (None)
    eq = getattr(r['loops']['eq_state'], 'model', None) or held['state'][0]
    models = dict(eq_ground=held['ground'][0], eq_state=eq,
                  neq_state=held['state'][-1],
                  neq_ground=held['ground'][1] if len(held['ground']) > 1 else None)
    return dict(r, field=f, models=models, ground=models['eq_ground'],
                state=models['eq_state'],
                followed_root=_followed(held.get('root'), models))


def _followed(root, models):
    """{loop: [the root asked for, the root its model follows at the end]}
    for the state's two loops whose model follows a root (`followed_index`),
    zero-based: where a loop's charges reorder the roots, the state followed
    by overlap ends at another index (a record only; the loop's energy is that
    state's)."""
    out = {}
    # a root chosen by its transition: the index it picked, not the one asked
    picked = getattr(models.get('eq_state'), 'picked', None)
    if picked is not None:
        root = picked
    for loop in ('eq_state', 'neq_state'):
        at = getattr(models[loop], 'followed_index', None)
        end = None if at is None or root is None else at()
        if end is not None:
            out[loop] = [int(root), int(end)]
    return out


#: `properties_in_s0_charges`: the chain the properties were evaluated on
PROPS_ON_EQ_STATE, PROPS_REBUILT = 'eq_state', 'rebuilt_in_s0_charges'
PROPS_ON_NEQ_STATE, PROPS_NOT_EVALUATED = 'neq_state', 'not_evaluated'
#: the flags of an equilibrium loop that broke: its chain is not the state's
EQ_LOOP_BROKE = ('solvation_loop_refreeze_failed', 'solvation_loop_state_failed')


def properties_in_s0_charges(r, m, evaluate):
    """(evaluation, which chain, event) of the properties of the state of a
    `vertical` result `r` at m in S0's equilibrium charges: evaluate(chain,
    mf) on the chain of r's equilibrium model (r['state']) at S0's
    equilibrium mean field (r['ground'].mf), which chain PROPS_ON_EQ_STATE
    and no event.

    That chain froze its conventions in the state's own charges. Where S0's
    reaction field mixes orbitals across its frozen units there
    (`ConventionsLost`; the state's non-equilibrium loop meets the same
    field in its first cycle), the surface is rebuilt ONCE at m: the
    orbitals the refusal names are absorbed, the model refrozen there
    (`GWBSEState.refrozen`, the absorbed groups and the followed root
    carried) and called once in S0's equilibrium charges
    (r['loops']['eq_ground'].q), which freezes its chain in that mean field;
    the properties are evaluated on that chain at that model's mean field,
    which chain PROPS_REBUILT, the event {'refrozen', 'lost', 'absorbed'}
    as a loop's (`solvation_loop.equilibrate`'s refreeze), warned about and
    flagged 'vert_properties_refrozen'. A loss on the rebuilt chain raises,
    naming both. Nothing else is caught: without a loss the evaluation is the
    one it was.

    A BROKEN EQUILIBRIUM LOOP (its flags hold one of EQ_LOOP_BROKE, or its
    model holds no chain: a rebuild that raised before it built one) leaves
    a chain that is not the state's: the one its loop failed on, frozen in
    charges the state never converged in, possibly half rebuilt. Its
    properties are then evaluated on the non-equilibrium loop's chain at
    S0's equilibrium mean field, a chain frozen in S0's charges (a surface of
    its own where the equilibrium loop rebuilt the shared one, `vertical`),
    which chain PROPS_ON_NEQ_STATE, warned about and flagged
    'vert_properties_on_neq_chain'; where that raises too (a StepFailed,
    ConventionsLost included), no properties: (None, PROPS_NOT_EVALUATED,
    the event {'evaluated': False, 'refused'}), warned about and flagged
    'vert_properties_not_evaluated', and the absorption stands."""
    model = r['state']
    broke = (bool(set((r.get('flags') or {}).get('eq_state', ())) & set(EQ_LOOP_BROKE))
             or getattr(model, 'chain', None) is None)
    if broke:
        return _properties_on_neq_chain(r, evaluate)
    try:
        return evaluate(model.chain, r['ground'].mf), PROPS_ON_EQ_STATE, None
    except ConventionsLost as exc:
        first = exc
    conventions = first.conventions
    if first.mixing and conventions is not None:
        links = tuple(getattr(first, 'links', ()))
        if links:
            conventions.absorb(first.mixing, links)
        else:
            conventions.absorb(first.mixing)
    fresh = model.refrozen(m, model.lr_environment)
    fresh(*r['field'].operator(r['loops']['eq_ground'].q))
    try:
        ev = evaluate(fresh.chain, fresh.mf)
    except ConventionsLost as again:
        raise ConventionsLost(
            "the state's properties in S0's equilibrium charges: its "
            "equilibrium chain cannot be read there (ConventionsLost: "
            f"{first}), and the surface rebuilt there once cannot be read "
            f"either (ConventionsLost: {again})", mixing=again.mixing,
            conventions=again.conventions) from again
    absorbed = ([] if conventions is None else
                [[int(p) for p in g] for g in conventions.absorbed_at_keys()])
    event = {'refrozen': True, 'lost': f'ConventionsLost: {first}',
             'absorbed': absorbed}
    flag('vert_properties_refrozen',
         "the state's chain, frozen in its own equilibrium charges, cannot be "
         "read in S0's equilibrium mean field at these nuclei "
         f"(ConventionsLost: {first}); its surface was rebuilt there once, "
         f"orbital groups {absorbed} absorbed, and the properties are those "
         "of the rebuilt chain in S0's equilibrium charges", RuntimeWarning,
         stacklevel=2)
    return ev, PROPS_REBUILT, event


def _properties_on_neq_chain(r, evaluate):
    """`properties_in_s0_charges` where the state's equilibrium loop broke
    (its docstring): the non-equilibrium loop's chain at S0's equilibrium
    mean field, else no properties."""
    eq_flags = sorted((r.get('flags') or {}).get('eq_state', ()))
    neq = (r.get('models') or {}).get('neq_state')
    chain = getattr(neq, 'chain', None)
    try:
        if chain is None:
            raise StepFailed('the non-equilibrium loop of the state holds no '
                             'chain')
        ev = evaluate(chain, r['ground'].mf)
    except StepFailed as exc:
        refused = f'{type(exc).__name__}: {exc}'
        flag('vert_properties_not_evaluated',
             "the state's equilibrium loop broke "
             f"({', '.join(eq_flags) or 'no chain'}), and its "
             "non-equilibrium loop's chain cannot be evaluated in S0's "
             f'equilibrium mean field either ({refused}): no properties; the '
             'absorption stands', RuntimeWarning, stacklevel=3)
        return None, PROPS_NOT_EVALUATED, {'evaluated': False,
                                           'refused': refused}
    flag('vert_properties_on_neq_chain',
         "the state's equilibrium loop broke "
         f"({', '.join(eq_flags) or 'no chain'}): its chain is not the "
         "state's, and the properties are those of the non-equilibrium "
         "loop's chain, frozen in S0's charges, in S0's equilibrium mean "
         'field', RuntimeWarning, stacklevel=3)
    return ev, PROPS_ON_NEQ_STATE, {'on': PROPS_ON_NEQ_STATE,
                                    'eq_flags': eq_flags}


def walk_vs_vertical(kind, g_walk, g_vertical, refrozen, tol_energy):
    """(gap, flagged): G_eq of `kind` at a walk's minimum on the walk's
    surface minus the same on the vertical's; flagged and warned about above
    REFREEZE_TOL_MEV for a refrozen walk (the refreeze loop's bar), above
    WALK_VERTICAL_G_FLAG_FACTOR loop tolerances `tol_energy` for one that was
    not (the policy: refuse inputs, warn numerics)."""
    gap = g_walk - g_vertical
    bar = (REFREEZE_TOL_MEV / HARTREE_TO_MEV if refrozen
           else WALK_VERTICAL_G_FLAG_FACTOR * tol_energy)
    if abs(gap) > bar:
        flag('walk_vs_vertical',
             f'{kind} at its minimum: G_eq on the walk\'s surface and on '
             f'the vertical\'s differ by {gap:.2e} Ha (> {bar:.0e}): the two '
             'surfaces froze their conventions at different geometries',
             RuntimeWarning, stacklevel=2)
    return gap, abs(gap) > bar


def in_slow_charges(make_state, kind, m, field, slow, q0, loop_kw,
                    checkpoint=None):
    """The loop of `kind` (a surface of `make_state`, its chain built at m)
    at m in the slow charges `slow` = (q_s, c_s) of another state's
    equilibrium there (`solvation_loop.slow_charges`), started from the
    charges q0: G_neq(kind | that state) (a `LoopResult`), the vertical
    energy of a state above the one the solvent equilibrated with, e.g. T2
    and T3 at the T1 minimum. A surface the loop's charges make unreadable
    is rebuilt once at m (`equilibrate`'s refreeze, as the vertical's loops
    are); one that cannot be rebuilt ends the loop unconverged and flagged
    'solvation_loop_refreeze_failed'. Only its energy is taken, so it stops
    once its G has settled (`equilibrate`'s settle). checkpoint: the loop's
    (`equilibrate`'s), so a relaunch resumes it."""
    return sl.equilibrate(make_state(kind)(m, field), field, slow=slow, q0=q0,
                          refreeze=True, settle=True,
                          **({} if checkpoint is None else
                             {'checkpoint': checkpoint}), **loop_kw)
