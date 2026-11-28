"""The stages of a TADF run for a correlated wavefunction method given as a
plug-in (ADC(2) now, `method_plugins.ADC2Plugin`; CC2 to come), with the
records, the store and the relaunch of the GW-BSE stages (`stages`).

    s0    the ground-state minimum R0 of the method's own ground state (E_MP2
          for ADC(2), E_CC2 for CC2): a walk of its force from the input
          geometry, its progress kept after every accepted step
    hess  the S0 Hessian at R0 and its normal modes: central differences of
          that same force, each displaced force kept as it is computed
          ('numerical'), or an ORCA .hess file ('external', taken as given,
          flagged 'hess_ground_mismatch'); a saddle point at R0 is kept as
          'hess_failed' and refused
    vert  ONE evaluation at R0: the method's `StateMinimum` (energies of both
          spins, the spin-orbit table, the transition dipoles, d(S0,S1) and the
          second-order spin-vibronic derivative of <S1|H_SO|T1>)
    s1    the S1 walk from R0 (nudged off it), saddle-checked when declared,
          then ONE evaluation at its minimum
    t1    the T1 walk from the S1 minimum (nudged), then ONE evaluation there
    vib   the UISC model's promoting-mode derivatives: no plug-in supplies
          them yet, so the stage is refused by name and the TADF table, which
          does not read it, is the model
    rate  `rate_models.tadf_rate_table` off the stored records, every stage's
          numerical flags gathered under `numerical_flags`; with declared
          excited-state Hessians the Duschinsky block beside it

THE PLUG-IN (`MethodPlugin`) is all a method writes: its label, the settings
its records are a function of, its state models (S0, singlet, triplet: the
`SolvatedSurface` protocol, gas phase through `NoMedium`), and the
`StateMinimum` of one geometry. The driver core never names a method.

STORE AND RELAUNCH, as in `stages`: one directory, one record per stage
(`store.Store`), each under a stamp of what it is a function of (the
method's settings, the input geometry, the stage's own policies); another
stamp refuses. A stage whose record is held is not run again. Inside a walk
stage:

    <stage>_progress   the walk after its last accepted step; a relaunch
                       resumes a new walk there (`walks.restart_from`)
    <stage>_walked     the walk's minimum and its record, written before the
                       evaluation there: a relaunch evaluates again without
                       walking
    hess_forces/       each displaced force of the S0 Hessian

A walk that did not converge is kept in its stage record, flagged
'walk_not_converged', and the run goes on from where it stopped; a relaunch
that asks for that stage again sets the stage and every stage built on its
minimum aside into unconverged/<stage>-<time>/ (s0 takes every stage, s1
takes t1 and rate, t1 takes rate) and walks again from its progress.

The gas phase only: a continuum is refused by name (the method's solvent
arms run through `solvated`, whose minima are not yet stage records).
"""
import hashlib
import pathlib
import time

import numpy as np

from src.Base.numerical_flags import collecting, flag
from src.Base.numerics.constants import (EXTERNAL_HESSIAN_GEOMETRY_TOL_BOHR, HARTREE_TO_CM,
                                         START_NUDGE_BOHR)
from src.Base.geometry.geometry import molecule_at
from src.environments.reaction_field import NoMedium
from src.gradients.solvated_surface import SolvatedSurface
from src.photophysics import duschinsky_rates, rate_models
from src.photophysics.minimum import GroundModes, StateMinimum
from src.photophysics.records import StageRefused, log
from src.photophysics.walks import (checked_minimum, progress_writer, restart_from,
                                    walk_progress)
from src.properties.duschinsky import read_orca_hessian
from src.properties.excitations import relaxation_fields, relaxation_flags
from src.properties.hessian import surface_hessian, translation_residual
from src.properties.optimize import relax, resolved_conv, saddle_test
from src.properties.vibronic import normal_modes

#: The stages in the order they run.
STAGE_ORDER = ('s0', 'hess', 'vert', 's1', 't1', 'vib', 'rate')
#: The stages a run takes when none are named (the TADF model: no vib).
DEFAULT_STAGES = ('s0', 'hess', 'vert', 's1', 't1', 'rate')
#: The stages built on each walk's minimum, set aside with it when it walks again.
BUILT_ON = {'s0': ('s0', 'hess', 'vert', 's1', 't1', 'vib', 'rate'),
            's1': ('s1', 't1', 'vib', 'rate'), 't1': ('t1', 'vib', 'rate')}
#: The S0 Hessian's routes.
HESSIAN_ROUTES = ('numerical', 'external')
#: The walk's convergence bar on the force (`relax`'s default).
WALK_GRAD_MAX = resolved_conv(None)['opt_grad_max']


class MethodPlugin:
    """What a method gives the stage driver (module docstring). Subclass and
    fill every method; `name` is the `StateMinimum.method` label its
    minima carry ('adc2', 'cc2').

    settings()             JSON-able dict: everything the method's numbers
                           are a function of (basis, fits, frozen core,
                           roots, tracking, its Numerics' identity), in
                           every stage's stamp
    make_state(kind, n_states)
                           kind 'S0', 'singlet' or 'triplet' -> build(mol,
                           field), the state model `SolvatedSurface` walks
                           (energy and force of that state at mol, in
                           `field`; an excited one the lowest root of its
                           spin among n_states)
    minimum(mol, where, n_states)
                           the `StateMinimum` of the geometry mol, where
                           'R0', 'S1' or 'T1', the n_states lowest roots of
                           each spin, emitter 'S1' and reservoir 'T1', with
                           the spin-orbit table and every derivative the
                           method has (d_ground included)
    numerics               the run's `Numerics` (its walk section every walk's)
    """
    name = None
    numerics = None

    def settings(self):
        raise NotImplementedError

    def make_state(self, kind, n_states):
        raise NotImplementedError

    def minimum(self, mol, where, n_states):
        raise NotImplementedError


class MethodRun:
    """One run's state: the plug-in, the input molecule, the store and the
    policies. saddle_check: a saddle check at the S1 and T1 minima;
    hessian: 'numerical' or 'external' (an ORCA .hess path in
    external_hessian); n_states: the roots of each spin in every
    evaluation (at least 2: the spin-vibronic paths run through the next
    root); temperature K and lambda_env_ev eV (the surroundings' classical
    reorganization, the Franck-Condon line's broadening), required as the
    GW-BSE declaration requires them; manifold_gaps 'stacked' or
    'adiabatic': the rate table's; hessians: declared S0, S1 and T1 Hessian
    files (`duschinsky_rates.ExcitedHessians`, e.g. ORCA's, or FD of the
    method's forces written as such), the table then carrying ISC, RISC and
    k_IC on their Duschinsky baths under 'duschinsky', as the GW-BSE rate
    stage does."""

    def __init__(self, plugin, mol, store, *, saddle_check, temperature, lambda_env_ev,
                 hessian='numerical', external_hessian=None, n_states=3,
                 manifold_gaps='stacked', environment='gas', hessians=None):
        if environment != 'gas':
            raise StageRefused(f'environment {environment!r}: the method stage driver runs '
                               f'the gas phase; a continuum runs through `solvated`')
        if hessian not in HESSIAN_ROUTES:
            raise StageRefused(f'hessian={hessian!r}: one of {HESSIAN_ROUTES}')
        if (hessian == 'external') != (external_hessian is not None):
            raise StageRefused('the external Hessian route takes a file, and a file '
                               'only that route')
        if n_states < 2:
            raise StageRefused(f'n_states={n_states}: the spin-vibronic paths run '
                               f'through the second root of each spin')
        if not isinstance(plugin, MethodPlugin) or plugin.name is None:
            raise StageRefused(f'{plugin!r} is not a named MethodPlugin')
        self.plugin, self.mol0, self.store = plugin, mol, store
        self.saddle_check, self.hessian = bool(saddle_check), hessian
        self.external_hessian, self.n_states = external_hessian, int(n_states)
        self.temperature = float(temperature)
        self.lambda_env_ev, self.manifold_gaps = float(lambda_env_ev), manifold_gaps
        self.hessians = hessians

    # ------------------------------------------------------------ stamps
    def stamp(self, stage):
        """What the record `stage` is a function of (module docstring)."""
        base = {'driver': 'method_stages', 'method': self.plugin.name,
                'settings': self.plugin.settings(),
                'elements': [self.mol0.atom_pure_symbol(i) for i in range(self.mol0.natm)],
                'input_bohr': np.asarray(self.mol0.atom_coords(), float).round(10).tolist()}
        own = {'s0': {},
               'hess': {'hessian': self.hessian,
                        'external_hessian': (None if self.external_hessian is None else
                                             hashlib.sha256(pathlib.Path(
                                                 self.external_hessian).read_bytes()).hexdigest())},
               'vert': {'n_states': self.n_states},
               's1': {'n_states': self.n_states, 'saddle_check': self.saddle_check},
               't1': {'n_states': self.n_states, 'saddle_check': self.saddle_check},
               'vib': {},
               'rate': {'temperature': self.temperature,
                        'lambda_env_ev': self.lambda_env_ev,
                        'manifold_gaps': self.manifold_gaps,
                        'hessians': (None if self.hessians is None
                                     else dict(self.hessians.sha256))}}
        walk = stage.split('_')[0]
        return dict(base, stage=walk, **own.get(walk, {}))

    def reusable(self, name):
        return self.store.reusable(name, self.stamp(name))

    def read(self, name):
        return self.store.read(name, self.stamp(name))

    def write(self, name, record):
        self.store.write(name, record, self.stamp(name))

    def molecule(self, coords):
        return molecule_at(self.mol0, np.asarray(coords, float))

    def surface(self, kind, mol):
        make = self.plugin.make_state
        return SolvatedSurface(mol, NoMedium, make(kind, self.n_states),
                               label=f'{kind} gas', final_grad_max=WALK_GRAD_MAX,
                               make_ground=None if kind == 'S0' else make('S0', self.n_states),
                               numerics=self.plugin.numerics)

    # ------------------------------------------------------------- walks
    def walk(self, stage, kind, start, nudge):
        """(minimum molecule, walk record, flags) of the walk of `kind` from
        `start`, its progress kept, resumed where held, saddle-checked at
        the excited minima when declared."""
        t0 = time.time()
        name = f'{stage}_progress'
        stamp = self.stamp(name)
        first, restarted = {'checkpoint': progress_writer(self.store, name, stamp, start)}, None
        state = walk_progress(self.store, name, stamp, start)
        at = start
        if state is not None:
            at, first['hess_init'], restarted = restart_from(state, self.molecule)
            nudge = 0
        surf = self.surface(kind, start)

        def go(s, mol, nudge=0, **kw):
            return relax(s, mol, nudge=nudge, refreeze=0, numerics=self.plugin.numerics,
                         **kw)
        m, info = go(surf, at, nudge, **first)
        final = info.get('final_surface', surf)
        out = relaxation_fields(info)
        if restarted is not None:
            out['restarted_from'] = restarted
        flags = relaxation_flags(stage, info)
        if self.saddle_check and kind != 'S0' and out['converged']:
            m, again, chk, checked = checked_minimum(final, m, go, stage)
            out['saddle_check'] = {k: chk.get(k) for k in ('status', 'energy_drop',
                                                          'hessian_asymmetric')}
            flags = dict(flags, **checked) if again is None else checked
            if again is not None:
                out['first_walk'] = dict(out)
                out.update(relaxation_fields(again))
        out.update(coords_bohr=np.asarray(m.atom_coords(), float),
                   energy=float(final.total_energy(m)), wall_s=time.time() - t0)
        return m, out, flags

    def walked(self, stage, kind, start, nudge):
        """The stage's walk: '<stage>_walked' when held, else walked and
        written; (molecule, walk record, flags)."""
        name = f'{stage}_walked'
        if self.reusable(name):
            held = self.read(name)
            log(f'{stage}: walk stored')
            return self.molecule(held['walk']['coords_bohr']), held['walk'], held['flags']
        m, out, flags = self.walk(stage, kind, start, nudge)
        self.write(name, {'walk': out, 'flags': {k: str(v) for k, v in flags.items()}})
        if out['converged']:
            self.store.set_aside([n for n in self.store.names()
                                  if n.split('.')[0] == f'{stage}_progress'], 'finished')
        return m, out, {k: str(v) for k, v in flags.items()}

    def walk_again(self, stages):
        """Set aside each asked walk stage that is held unconverged, with
        the stages built on its minimum (module docstring)."""
        for stage in ('s0', 's1', 't1'):
            if stage not in stages or not self.store.has(stage):
                continue
            held = self.read(stage)
            if 'walk_not_converged' not in (held.get('numerical_flags') or {}):
                continue
            # every stage built on the minimum, with its walk's records (the
            # set-aside stage's own progress stays: the walk resumes there)
            built = BUILT_ON[stage]
            own = tuple(f'{s}_walked' for s in built) + tuple(
                f'{s}_progress' for s in built if s != stage)
            names = [n for n in self.store.names() if n.split('.')[0] in built + own]
            under = f'unconverged/{stage}-{time.strftime("%Y%m%dT%H%M%S")}'
            log(f'{stage}: held unconverged; {", ".join(sorted(set(n.split(".")[0] for n in names)))} '
                f'set aside into {under}, the walk goes again from its progress')
            self.store.set_aside(names, under)


# ------------------------------------------------------------------ stages
def ground_minimum(run):
    """s0: the method's ground-state minimum (module docstring)."""
    m, walk, flags = run.walked('s0', 'S0', run.mol0, 0)
    record = {'coords_bohr': walk['coords_bohr'], 'e0': walk['energy'], 'walk': walk,
              'numerical_flags': flags}
    run.write('s0', record)
    run.store.write_xyz('s0.xyz', m, f'{run.plugin.name} S0 minimum, E0 = {walk["energy"]:.10f}')
    log(f's0: E0 {walk["energy"]:.10f} Ha, converged {walk["converged"]}')
    return record


def ground_modes(run):
    """hess: the S0 Hessian at R0 and its normal modes (module docstring)."""
    t0 = time.time()
    mol = run.molecule(run.read('s0')['coords_bohr'])
    info, flags = {}, {}
    if run.hessian == 'numerical':
        log(f'hess: {6 * mol.natm} displaced forces of the {run.plugin.name} ground state at R0')
        got = []
        with collecting(got):
            hess = surface_hessian(run.surface('S0', mol), mol, verbose=run.store.root_rank,
                                   info=info, cache_dir=run.store.workdir('hess_forces'))
        flags.update({f['flag']: f['message'] for f in got})
    else:
        held = read_orca_hessian(str(run.external_hessian), mol,
                                 source=f'external file {run.external_hessian}')
        offset = float(np.abs(held.mol.atom_coords() - mol.atom_coords()).max())
        if offset > EXTERNAL_HESSIAN_GEOMETRY_TOL_BOHR:
            raise StageRefused(f'{run.external_hessian} is the Hessian of another geometry: '
                               f'an atom lies {offset:.2e} Bohr from R0; compute it at R0, '
                               f'{run.store.path("s0.xyz")}')
        hess = held.hessian
        info.update(external=str(run.external_hessian), max_offset_bohr=offset)
        msg = (f'the external Hessian {run.external_hessian} is taken as given at R0, the '
               f'minimum of the {run.plugin.name} ground state: its modes are those of the '
               f'energy the file was computed on')
        flag('hess_ground_mismatch', msg, RuntimeWarning)
        flags['hess_ground_mismatch'] = msg
    hess = np.asarray(hess, float)
    omega, modes, masses, _ = normal_modes(None, mol, hess=hess)
    n_imag = int((omega < 0).sum())
    saddle = saddle_test(hess, mol.atom_coords())
    record = {'hess': hess, 'omega': omega, 'modes': modes, 'masses': masses,
              'route': run.hessian, 'translation': translation_residual(hess),
              'info': info, 'saddle': saddle, 'numerical_flags': flags}
    run.write('hess_failed' if n_imag else 'hess', record)
    log(f'hess: {run.hessian}, {len(omega)} modes, {n_imag} imaginary, lowest '
        f'{(np.sort(omega) * HARTREE_TO_CM)[:3].round(1).tolist()} cm^-1', t0)
    if n_imag:
        raise StageRefused(f'{n_imag} imaginary modes at R0 (mode in hess_failed): a '
                           f'saddle point, and no rate is defined about one')
    return record


def _evaluated(run, stage, mol, where, extra):
    """The stage record of ONE evaluation at mol: its `StateMinimum`, the
    walk, and the flags of both."""
    got = []
    with collecting(got):
        m = run.plugin.minimum(mol, where, run.n_states)
    flags = dict(extra.get('numerical_flags') or {})
    flags.update({f['flag']: f['message'] for f in got})
    record = dict(extra, minimum=m.to_record(), numerical_flags=flags)
    run.write(stage, record)
    log(f'{stage}: E0 {m.e0:.8f}, S1 {m.omega["S1"] * 27.211386:.4f} eV, '
        f'T1 {m.omega["T1"] * 27.211386:.4f} eV, d_ground '
        f'{"none" if m.d_ground is None else f"{np.abs(m.d_ground).max():.3e}"}')
    return record


def vertical(run):
    """vert: ONE evaluation at R0."""
    return _evaluated(run, 'vert', run.molecule(run.read('s0')['coords_bohr']), 'R0', {})


def excited_minimum(run, stage):
    """s1 (from R0) or t1 (from the S1 minimum): the walk, then ONE
    evaluation at its minimum."""
    kind, start_from = {'s1': ('singlet', 's0'), 't1': ('triplet', 's1')}[stage]
    held = run.read(start_from)
    coords = held['coords_bohr'] if start_from == 's0' else held['walk']['coords_bohr']
    m, walk, flags = run.walked(stage, kind, run.molecule(coords), START_NUDGE_BOHR)
    return _evaluated(run, stage, m, stage.upper(), {'walk': walk, 'numerical_flags': flags})


def vib(run):
    """vib: refused (module docstring)."""
    raise StageRefused(f'vib: the UISC model\'s promoting-mode derivatives come from the '
                       f'GW-BSE stages; the {run.plugin.name} plug-in supplies none, and the '
                       f'TADF table does not read them')


def rates(run):
    """rate: the TADF table off the records; every stage's numerical flags
    under the table's `numerical_flags`."""
    need = ('hess', 'vert', 's1', 't1')
    missing = [n for n in need if not run.reusable(n)]
    if missing:
        raise StageRefused(f'rate: needs {", ".join(missing)}')
    records = {n: run.read(n) for n in need + ('s0',)}
    minima = [StateMinimum(**records[n]['minimum']) for n in ('vert', 's1', 't1')]
    table = rate_models.tadf_rate_table(
        GroundModes.from_record(records['hess']), *minima, run.mol0, run.temperature,
        run.lambda_env_ev, run.manifold_gaps)
    if run.hessians is not None:
        table['duschinsky'] = duschinsky_rates.duschinsky_alongside(
            run.hessians, *minima, run.mol0, run.temperature, run.lambda_env_ev,
            run.manifold_gaps)
    flags = {n: dict(r.get('numerical_flags') or {}) for n, r in records.items()}
    flags = {n: f for n, f in flags.items() if f}
    if table.get('numerical_flags'):
        flags['rate'] = table['numerical_flags']
    if (table.get('duschinsky') or {}).get('numerical_flags'):
        flags['duschinsky'] = table['duschinsky']['numerical_flags']
    table['numerical_flags'] = flags
    table['plugin'] = run.plugin.name
    run.write('rate', table)
    rate_models.print_rate_table(f'{run.plugin.name}, gas', table)
    return table


STAGES = {'s0': ground_minimum, 'hess': ground_modes, 'vert': vertical,
          's1': lambda run: excited_minimum(run, 's1'),
          't1': lambda run: excited_minimum(run, 't1'), 'vib': vib, 'rate': rates}


def run_stages(run, stages=None):
    """{stage: record} of the asked stages (default `DEFAULT_STAGES`) in
    order, each skipped where its record is held (module docstring)."""
    stages = DEFAULT_STAGES if stages is None else tuple(stages)
    unknown = [s for s in stages if s not in STAGE_ORDER]
    if unknown:
        raise StageRefused(f'stages {unknown}: the stages are {STAGE_ORDER}')
    run.walk_again(stages)
    out = {}
    for stage in STAGE_ORDER:
        if stage not in stages:
            continue
        if run.reusable(stage):
            log(f'{stage} stored')
            out[stage] = run.read(stage)
            continue
        out[stage] = STAGES[stage](run)
    return out
