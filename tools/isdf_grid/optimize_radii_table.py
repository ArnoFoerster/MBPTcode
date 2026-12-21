"""Optimize, gate and ship ISDF atomic-grid radii: one row of the radii table per
(element, basis, counts).

The recipe, the one every gated row of `optimized_radii.json` records:

  * the search (`search_atomic_radii`): 8 radial starting shapes, L-BFGS-B
    with the analytic gradient of the fit error
    (`src.gradients.isdf_radii_search`), in a box of r_max Bohr, on
    variables that keep every sub-shell's radii sorted and at least
    ISDF_RADII_MIN_GAP apart, wider where the fit resolves shells worse
    (`separable_ri.SeparatedRadii`, `separable_ri.ResolvabilityWarp`): a
    search on free log radii returns collapsed shells, two or three radii of
    one sub-shell at one radius;
  * a box ladder, narrow to wide (5, 8, 12, 16, 20 by default), each box
    seeded with the best-by-fit grid of the box before, so a wider box never
    returns a worse fit than one it contains;
  * the gate in every box: among that box's local minima, the one with the
    smallest exchange-matrix error ||K(ISDF) - K(DF)||_F per atom on a probe
    molecule holding the element (the fit error does not predict exchange:
    two carbon grids at 4.50e-04 differ 2.4x in |dE_x| on benzene), scores
    within SCORE_TIE a tie that the smaller fit error, then the earlier start
    breaks (`pick`); |dE_x| is recorded beside the score;
  * the row: across boxes, the box whose gated grid has the smallest probe
    error, ties broken the same way and then by the narrower box
    (`selection.by = exchange_probe_across_r_max`), the other boxes kept
    under `selection.rejected`.

A probe's other elements take their own best-by-fit grid from the same
search in their default box (`separable_ri.search_r_max`), so a score
isolates the target element's radii. Probes are aromatic where the element
admits it (a ring carries several times the per-atom exchange error of an
isolated double bond), hydrides otherwise.

One chain (element, basis, counts, every box) writes one JSON shard;
`--merge` folds shards into the table, adding new keys only and leaving
every existing row byte-identical; `--merge ... --replace REASON` instead
replaces rows the table holds (a re-optimization), recording the reason
and the keys under the table's `reoptimized`. A row with collapsed shells is
refused either way.

    python tools/isdf_grid/optimize_radii_table.py --element Se \\
        --basis def2-tzvpp --counts 40,25,15,5 --out shards/Se.json
    python tools/isdf_grid/optimize_radii_table.py --merge shards/*.json
    python tools/isdf_grid/optimize_radii_table.py --merge shards/*.json \\
        --replace "collapsed shells re-optimized"

Runs from any directory. A chain runs on one thread (`one_thread`), so its
row is the same at any OMP_NUM_THREADS; it still depends on the BLAS and the
machine (the descent is sensitive to the last digits of the gradient), so a
farm fixes them, divides rows over ranks, and a shard records them.
"""
import argparse
import contextlib
import glob
import json
import os
import platform
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__),
                                                '..', '..')))

import numpy as np  # noqa: E402
from pyscf import df, gto, scf  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from src.Base.basis.ri_fallback import (element_auxbasis, fallback_auxbasis,  # noqa: E402
                                         fallback_elements, paired_auxbasis)
from src.Base.factorization.isdf_jk import ISDFJK  # noqa: E402
from src.Base.factorization.separable_ri import (  # noqa: E402
    RADII_TABLE_SCHEMA, SHELL_ORDER, ResolvabilityWarp, SeparatedRadii, atomic_points,
    collapsed_shells, fit_settings, require_grid, search_r_max, shipped_key,
    start_radii, write_json_atomic)
from src.Base.numerics.constants import (ISDF_RADII_MIN_GAP,  # noqa: E402
                                         ISDF_RADII_RESOLVABILITY_REF)
from src.gradients.isdf_radii_search import (atomic_radii_adjoint,  # noqa: E402
                                             fit_error_coulomb_grad)

TABLE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..',
                                     'src', 'Base', 'factorization', 'data',
                                     'optimized_radii.json'))
SUBSHELL_POINTS = {'A1': 6, 'A2': 8, 'A3': 12, 'B1': 24}
BOXES = (5.0, 8.0, 12.0, 16.0, 20.0)
N_START = 8
MAXITER = 200
R_MIN = 0.05
#: Value an L-BFGS-B evaluation returns where the Gram matrix of a collapsed
#: grid is not positive definite: far above any fit error, so the step is
#: rejected.
COLLAPSED = 1e6
#: Two gate scores within this relative distance are a tie: the smaller fit
#: error wins, then the earlier candidate (starts in order, seeds last), and
#: across boxes the narrower box. Run on 2 and on 16 threads, the scores of
#: one carbon chain's candidates moved up to 30x while their fit errors moved
#: 25 %; below a few percent a score difference is not a property of the grid.
SCORE_TIE = 0.02


@contextlib.contextmanager
def one_thread():
    """Every BLAS and OpenMP pool of this process, and pyscf's, at one
    thread until exit. The search is a descent from fixed starts whose path
    the last digits of the gradient steer, so a reduction summed in another
    order lands it in another minimum: the C def2-tzvpp 40,25,15,5 chain
    returned radii up to 9.8 Bohr apart and another box at 16 and at 2
    threads. On one thread the order is fixed, so the row is the
    same at any OMP_NUM_THREADS on one machine and BLAS; a farm divides rows
    over ranks instead."""
    try:
        from threadpoolctl import threadpool_limits
    except ImportError as err:
        raise SystemExit('the radii search pins every pool to one thread and '
                         'needs threadpoolctl') from err
    from pyscf import lib
    saved = lib.num_threads()
    with threadpool_limits(limits=1):
        lib.num_threads(1)
        try:
            yield
        finally:
            lib.num_threads(saved)


def pick(scores, fits):
    """Index of the gated pick: the smallest score, a tie (SCORE_TIE) going
    to the smaller fit error, then to the earlier index."""
    best = min(scores)
    tied = [i for i, sc in enumerate(scores) if sc <= best * (1.0 + SCORE_TIE)]
    return min(tied, key=lambda i: (fits[i], i))

#: Gate probes, Angstrom, closed shell. Aromatic where the element admits it,
#: hydrides otherwise, a bare atom for the noble gases.
PROBES = {
    'H':  'C 1.396 0 0; C 0.698 1.209 0; C -0.698 1.209 0; C -1.396 0 0; C -0.698 -1.209 0; C 0.698 -1.209 0; '
          'H 2.479 0 0; H 1.240 2.147 0; H -1.240 2.147 0; H -2.479 0 0; H -1.240 -2.147 0; H 1.240 -2.147 0',
    'C':  'C 1.396 0 0; C 0.698 1.209 0; C -0.698 1.209 0; C -1.396 0 0; C -0.698 -1.209 0; C 0.698 -1.209 0; '
          'H 2.479 0 0; H 1.240 2.147 0; H -1.240 2.147 0; H -2.479 0 0; H -1.240 -2.147 0; H 1.240 -2.147 0',
    'N':  'N 0 1.395 0; C 1.145 0.720 0; C 1.190 -0.665 0; C 0 -1.390 0; C -1.190 -0.665 0; C -1.145 0.720 0; '
          'H 2.060 1.290 0; H 2.150 -1.170 0; H 0 -2.475 0; H -2.150 -1.170 0; H -2.060 1.290 0',
    'O':  'O 0 1.165 0; C 1.094 0.348 0; C 0.716 -0.955 0; C -0.716 -0.955 0; C -1.094 0.348 0; '
          'H 2.062 0.812 0; H 1.365 -1.821 0; H -1.365 -1.821 0; H -2.062 0.812 0',
    'S':  'S 0 1.190 0; C 1.235 0.038 0; C 0.708 -1.235 0; C -0.708 -1.235 0; C -1.235 0.038 0; '
          'H 2.246 0.404 0; H 1.297 -2.137 0; H -1.297 -2.137 0; H -2.246 0.404 0',
    'Se': 'Se 0 1.336 0; C 1.286 0 0; C 0.715 -1.245 0; C -0.715 -1.245 0; C -1.286 0 0; '
          'H 2.363 0.084 0; H 1.287 -2.161 0; H -1.287 -2.161 0; H -2.363 0.084 0',
    'F':  'F 0 2.740 0; C 0 1.390 0; C 1.209 0.694 0; C 1.209 -0.698 0; C 0 -1.394 0; C -1.209 -0.698 0; C -1.209 0.694 0; '
          'H 2.147 1.238 0; H 2.147 -1.240 0; H 0 -2.477 0; H -2.147 -1.240 0; H -2.147 1.238 0',
    'Cl': 'Cl 0 3.120 0; C 0 1.390 0; C 1.209 0.694 0; C 1.209 -0.698 0; C 0 -1.394 0; C -1.209 -0.698 0; C -1.209 0.694 0; '
          'H 2.147 1.238 0; H 2.147 -1.240 0; H 0 -2.477 0; H -2.147 -1.240 0; H -2.147 1.238 0',
    'Br': 'Br 0 3.290 0; C 0 1.390 0; C 1.209 0.694 0; C 1.209 -0.698 0; C 0 -1.394 0; C -1.209 -0.698 0; C -1.209 0.694 0; '
          'H 2.147 1.238 0; H 2.147 -1.240 0; H 0 -2.477 0; H -2.147 -1.240 0; H -2.147 1.238 0',
    'Mg': 'Mg 0 0 0; O 0 0 1.78; O 0 0 -1.78; H 0 0.94 2.05; H 0 -0.94 -2.05',
    'Li': 'Li 0 0 0; H 0 0 1.595',
    'Be': 'Be 0 0 0; H 0 0 1.334; H 0 0 -1.334',
    'B':  'B 0 0 0; H 1.19 0 0; H -0.595 1.031 0; H -0.595 -1.031 0',
    'Na': 'Na 0 0 0; H 0 0 1.887',
    'Al': 'Al 0 0 0; H 1.59 0 0; H -0.795 1.377 0; H -0.795 -1.377 0',
    'Si': 'Si 0 0 0; H 0.855 0.855 0.855; H -0.855 -0.855 0.855; H -0.855 0.855 -0.855; H 0.855 -0.855 -0.855',
    'P':  'P 0 0 0; H 1.194 0 0.770; H -0.597 1.034 0.770; H -0.597 -1.034 0.770',
    'He': 'He 0 0 0', 'Ne': 'Ne 0 0 0', 'Ar': 'Ar 0 0 0',
}


class Probe:
    """One probe molecule, its density-fitted RHF density, and the other
    elements' grids; `k_error` scores a candidate grid of the target element."""

    def __init__(self, element, basis, counts, n_start=N_START, maxiter=MAXITER):
        self.element = element
        self.mol = gto.M(atom=PROBES[element], basis=basis, verbose=0)
        # an element the -ri family lacks (Mg at aug-cc-pV{D,T}Z) takes the
        # registered composite set, as a production route does
        self.aux = (fallback_auxbasis(basis) if fallback_elements(basis)
                    else paired_auxbasis(basis))
        elements = sorted({self.mol.atom_pure_symbol(i)
                           for i in range(self.mol.natm)})
        self.others = {
            el: search_atomic_radii(el, basis, element_auxbasis(el, basis, self.aux),
                                    counts, search_r_max(el, n_start),
                                    n_start=n_start, r_min=R_MIN,
                                    maxiter=maxiter)[0]
            for el in elements if el != element}
        if self.mol.natm == 1:      # a bare atom: the atom's probe densities
            self.dm = None
        else:
            mf = scf.RHF(self.mol).density_fit(auxbasis=self.aux)
            mf.kernel()
            self.dm = mf.make_rdm1()
        self.name = f'{element} probe, {self.mol.natm} atoms'

    def k_error(self, radii):
        """(score, |dE_x|), both in mHa per atom, with the target element on
        `radii`: the score is the Frobenius norm of K(ISDF) - K(DF) in the
        Loewdin-orthonormal AO basis (`exchange_error`), |dE_x| its energy."""
        jk = ISDFJK(self.mol, auxbasis=self.aux,
                    radii={**self.others, self.element: radii},
                    check_tol=None, progress=False)
        norm, energy = exchange_error(jk, self.dm, both=True)
        return norm * 1e3 / self.mol.natm, energy * 1e3 / self.mol.natm


def search_atomic_radii(element, basis, auxbasis, counts, r_max, n_start=8,
                        r_min=0.05, maxiter=200, seed_radii=None, origin=False,
                        numerics=None, warp=None):
    """(best radii, best fit error, [(radii, fit error)] of every start).

    Minimizes the fit error of one isolated atom of `element` over its radii
    in the box [r_min, r_max] Bohr, from `n_start` radial shapes and then
    each grid of `seed_radii` (a dict or a list of dicts, clipped into the
    box) as one more start. A seed is normally the optimum of a narrower box:
    `r_max` is both the bound and the scale every shape is drawn on, so
    without it a wider box can return a worse optimum than a box it contains.
    """
    require_grid(counts, None, 'search_atomic_radii')
    # The fit involves only basis functions, never the electron count, but
    # gto.M insists on a consistent spin for an odd-Z atom.
    atom = gto.M(atom=f'{element} 0 0 0', basis=basis, verbose=0,
                 spin=gto.charge(element) % 2)
    auxatom = df.addons.make_auxmol(atom, auxbasis=auxbasis)

    # sorted radii at least ISDF_RADII_MIN_GAP apart, wider where shells
    # resolve worse (`SeparatedRadii`, `ResolvabilityWarp`; `warp` measured
    # on this atom over a range holding [r_min, r_max]): free log radii
    # return collapsed shells (133 shipped rows have a gap below 1e-4), a
    # uniform floor a ladder of near-duplicate shells packed at r_min
    if warp is None:
        warp = ResolvabilityWarp(atom, auxatom, r_min, r_max, numerics=numerics)
    space = SeparatedRadii(counts, r_min, r_max, warp=warp)
    decode = space.decode

    def objective_and_grad(x):
        radii = decode(x)
        try:
            e, P = fit_error_coulomb_grad(
                atom, auxatom, atomic_points(radii, origin=origin),
                numerics=numerics)
        except np.linalg.LinAlgError:          # cho_factor on a degenerate grid
            return COLLAPSED, np.zeros_like(x)
        dr = atomic_radii_adjoint(radii, P, origin=origin)
        # dE/dln r = r dE/dr, then through the separated variables
        return e, space.chain(x, {n: dr[n] * np.atleast_1d(radii[n])
                                  for n in radii})

    seeds = [] if seed_radii is None else (
        [seed_radii] if isinstance(seed_radii, dict) else list(seed_radii))
    # n_start=0 with seeds runs the seeds alone, in the order given
    starts = [space.encode(start_radii(counts, r_min, r_max, k))
              for k in range(n_start if seeds else max(1, n_start))]
    for seed in seeds:
        # clipped into the box and its gaps widened to the floor by `encode`
        starts.append(space.encode(seed))
    bounds = space.bounds
    best, candidates = None, []
    for x0 in starts:
        r = minimize(objective_and_grad, x0, method='L-BFGS-B', jac=True,
                     bounds=bounds, options={'maxiter': maxiter})
        candidates.append((decode(r.x), float(r.fun)))
        if best is None or r.fun < best.fun:
            best = r
    return decode(best.x), float(best.fun), candidates


def search_settings(r_max, n_start, r_min, maxiter, numerics=None):
    """The recipe a row records under `optimizer`: every argument that moves
    the radii this search returns (seeds aside, which a row records as its
    provenance)."""
    l_max_second, regularization = fit_settings(numerics, 'l_max_second',
                                                'regularization')
    return {'basin_hopping': 0, 'jac': True, 'l_max_second': l_max_second,
            'maxiter': int(maxiter), 'min_gap': ISDF_RADII_MIN_GAP,
            'resolvability_ref': ISDF_RADII_RESOLVABILITY_REF,
            'gate_score': 'k_frobenius_loewdin', 'score_tie': SCORE_TIE,
            'threads': 1,
            'n_start': int(n_start),
            'r_max': float(r_max), 'r_min': float(r_min),
            'regularization': regularization, 'seed': 0, 'step': 0.35,
            'temperature': 0.5}


def exchange_error(jk, dm=None, both=False):
    """max |E_x(ISDF-K) - E_x(DF-K)| in Ha over the densities: `dm`, or a
    bare atom's guess densities (`ISDFJK.probe_densities`), E_x = -1/4
    tr(D K) for a closed-shell D. With `both`, (max ||dK||_F, max |dE_x|):
    ||dK||_F the Frobenius norm of K(ISDF) - K(DF) in the Loewdin-orthonormal
    AO basis, the gate's score, since an energy error is a signed sum that
    cancels (a pick by |dE_x| among some 45 local minima is a pick of the
    luckiest cancellation). The DF-K reference stores the three-index
    tensor, so this scores grids on small probe molecules only."""
    if not jk.built:
        jk.build()
    dms = jk.probe_densities() if dm is None else {'dm': dm}
    ref = df.DF(jk.mol, auxbasis=jk.auxmol.basis)
    ref.build()
    nao = jk.mol.nao_nr()
    worst, worst_norm = 0.0, 0.0
    if both:
        e, v = np.linalg.eigh(jk.mol.intor('int1e_ovlp'))
        x = (v / np.sqrt(e)) @ v.T
    for d in dms.values():
        d = np.asarray(d).reshape(-1, nao, nao)[0]
        k_ref = ref.get_jk(d, hermi=1, with_j=False)[1]
        k = jk.get_jk(d, hermi=1, with_j=False)[1]
        worst = max(worst, abs(-0.25 * np.einsum('ij,ji->', k, d)
                               + 0.25 * np.einsum('ij,ji->', k_ref, d)))
        if both:
            worst_norm = max(worst_norm, float(np.linalg.norm(x @ (k - k_ref) @ x)))
    return (worst_norm, float(worst)) if both else float(worst)


def parse_counts(text):
    return dict(zip(SHELL_ORDER, (int(c) for c in text.split(','))))


def points(counts):
    return sum(SUBSHELL_POINTS[n] * int(counts[n]) for n in SHELL_ORDER)


def as_lists(radii):
    return {k: [float(x) for x in np.atleast_1d(v)] for k, v in radii.items()}


def cpu_model():
    """The CPU model the system reports, for a row's provenance."""
    try:
        with open('/proc/cpuinfo') as fh:
            for line in fh:
                if line.startswith('model name'):
                    return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or 'unrecorded'


def run_chain(element, basis, counts, boxes=BOXES, n_start=N_START,
              maxiter=MAXITER, gate=True, machine=None, out=None, auxbasis=None):
    """Every box of the ladder for one (element, basis, counts): its
    candidates' fit errors and probe errors, and the gated and best-by-fit
    grids, each box seeded from the one before. With `out`, the shard is
    written after every box and a run finds the boxes already there and goes
    on from the last of them, seeded from its best fit."""
    # the element's set paired with the basis, or the one a row is keyed on
    # where it names another (`--auxbasis`, a re-optimized row)
    aux = auxbasis or element_auxbasis(element, basis, paired_auxbasis(basis))
    shard = {'element': element, 'basis': basis, 'auxbasis': aux,
             'counts': counts, 'n_start': n_start, 'maxiter': maxiter,
             'r_min': R_MIN, 'gated': gate, 'probe': None, 'boxes': [],
             'settings': search_settings(0.0, n_start, R_MIN, maxiter),
             'provenance': {'machine': machine or cpu_model(),
                            'threads': 1,        # `one_thread`, whatever OMP says
                            'mkl_cbwr': os.environ.get('MKL_CBWR'),
                            'python': platform.python_version(),
                            'numpy': np.__version__}}
    if out is not None and os.path.exists(out):
        with open(out) as fh:
            held = json.load(fh)
        same = ('element', 'basis', 'auxbasis', 'counts', 'n_start', 'maxiter',
                'r_min', 'gated', 'provenance')
        if any(held[k] != shard[k] for k in same):
            raise SystemExit(f'{out} holds another chain or another recipe; '
                             f'remove it or write elsewhere')
        shard = held
    done = {b['r_max'] for b in shard['boxes']}
    seed = None
    if shard['boxes']:
        seed = {k: np.asarray(v, float)
                for k, v in shard['boxes'][-1]['best_fit_radii'].items()}
    todo = [b for b in sorted(boxes) if b not in done]
    if any(b < max(done, default=0.0) for b in todo):
        raise SystemExit(f'{out}: boxes {todo} lie inside boxes already run '
                         f'({sorted(done)}); a ladder runs narrow to wide')
    with one_thread():
        return _run_boxes(shard, element, basis, aux, counts, todo, seed,
                          n_start, maxiter, gate, out)


def _run_boxes(shard, element, basis, aux, counts, todo, seed, n_start,
               maxiter, gate, out):
    """`run_chain`'s boxes, on one thread (`one_thread`)."""
    probe = Probe(element, basis, counts, n_start, maxiter) if gate and todo else None
    if probe is not None:
        shard['probe'] = probe.name
    for box in todo:
        t0 = time.time()
        _, best_fit, cands = search_atomic_radii(
            element, basis, aux, counts, box, n_start=n_start, r_min=R_MIN,
            maxiter=maxiter, seed_radii=seed)
        fits = [f for _, f in cands]
        probed = [probe.k_error(r) for r, _ in cands] if gate else None
        scores = [p[0] for p in probed] if gate else None
        chosen = pick(scores, fits) if gate else int(np.argmin(fits))
        by_fit = int(np.argmin(fits))
        shard['boxes'].append({
            'r_max': box, 'seeded': seed is not None,
            'candidates': [{'fit_error': f,
                            'score_mHa_per_atom': (None if not gate
                                                   else scores[i]),
                            'dE_x_mHa_per_atom': (None if not gate
                                                  else probed[i][1])}
                           for i, f in enumerate(fits)],
            'chosen': chosen, 'best_by_fit': by_fit,
            'radii': as_lists(cands[chosen][0]),
            'best_fit_radii': as_lists(cands[by_fit][0]),
            'seconds': time.time() - t0})
        print(f'{element:2s} {basis} {points(counts)} pts r_max {box:4.1f}: '
              f'best fit {best_fit:.3e}, chosen fit {fits[chosen]:.3e}'
              + ('' if not gate else f' |dK| {scores[chosen]:.3e} |dE_x| '
                 f'{probed[chosen][1]:.3e} mHa/atom')
              + f' [{time.time() - t0:.0f}s]', flush=True)
        if out is not None:
            write_json_atomic(out, shard)
        # the next box starts from this box's best fit: containment bounds the
        # fit error, not the gate's pick
        seed = {k: np.asarray(v, float) for k, v in cands[by_fit][0].items()}
    return shard


def row_from_shard(shard):
    """The table row of one chain: the box whose gated grid scores best."""
    boxes = shard['boxes']
    gated = shard['gated']

    def entry(b, i):
        c = b['candidates'][i]
        return {'fit_error': c['fit_error'], 'jac': True,
                'n_start': shard['n_start'], 'r_max': b['r_max'],
                'score_mHa_per_atom': c['score_mHa_per_atom'],
                'source': 'optimized'}

    chosen_entries = [entry(b, b['chosen']) for b in boxes]
    if gated:       # a tie goes to the smaller fit error, then the narrower box
        win = pick([e['score_mHa_per_atom'] for e in chosen_entries],
                   [e['fit_error'] for e in chosen_entries])
    else:
        win = min(range(len(boxes)), key=lambda j: chosen_entries[j]['fit_error'])
    fit_win = min(range(len(boxes)),
                  key=lambda j: boxes[j]['candidates'][boxes[j]['best_by_fit']]['fit_error'])
    chosen = chosen_entries[win]
    settings = dict(shard['settings'], r_max=boxes[win]['r_max'])
    return {'auxbasis': shard['auxbasis'], 'basis': shard['basis'],
            'counts': {k: int(shard['counts'][k]) for k in SHELL_ORDER},
            'element': shard['element'], 'fit_error': chosen['fit_error'],
            'gated': gated, 'optimizer': settings, 'origin': False,
            'points': points(shard['counts']), 'radii': boxes[win]['radii'],
            'score_mHa_per_atom': chosen['score_mHa_per_atom'],
            'score_verified': False,
            'selection': {
                'best_by_fit': entry(boxes[fit_win], boxes[fit_win]['best_by_fit']),
                'by': ('exchange_probe_across_r_max' if gated
                       else 'fit_error_across_r_max'),
                'chosen': chosen, 'n_candidates': len(boxes),
                'other_tiers': [], 'probe': shard['probe'],
                'rejected': [e for j, e in enumerate(chosen_entries) if j != win]},
            'tier': 'optimized',
            # where the search ran: its minimum depends on the BLAS, the
            # thread count and the machine
            'provenance': shard['provenance']}


def merge(paths, table=TABLE, replace=None, date=None):
    """Add the shards' rows to the table; an existing key is refused, and so
    is a row with collapsed shells (`collapsed_shells`).

    replace: a reason. Then every shard's key must already be in the table,
    its row is replaced and carries the replaced row whole under `replaces`
    (with the date and the reason), one entry {date, reason, keys} is
    appended to the table's `reoptimized` record, as `restorations` records
    rows put back, and rows the shards do not name keep their bytes."""
    with open(table) as fh:
        raw = json.load(fh)
    if raw.get('schema') != RADII_TABLE_SCHEMA:
        raise SystemExit(f'{table}: schema {raw.get("schema")!r}, expected '
                         f'{RADII_TABLE_SCHEMA}')
    added = {}
    for path in paths:
        with open(path) as fh:
            shard = json.load(fh)
        row = row_from_shard(shard)
        key = shipped_key(row['element'], row['basis'], row['auxbasis'],
                           row['counts'])
        bad = collapsed_shells(row['radii'])
        if bad:
            raise SystemExit(f'{key} ({path}) has shells closer than '
                             f'ISDF_RADII_MIN_GAP = {ISDF_RADII_MIN_GAP:g}: {bad}')
        if key in added:
            raise SystemExit(f'{key} is in two shards ({path})')
        if replace is None and key in raw['rows']:
            raise SystemExit(f'{key} is already in the table ({path}); a merge '
                             f'adds rows and never replaces one')
        if replace is not None and key not in raw['rows']:
            raise SystemExit(f'{key} is not in the table ({path}); --replace '
                             f'replaces rows and never adds one')
        if replace is not None:
            # the row replaced, whole: its radii, tier, recipe and the
            # criterion it was selected by stay on record with the new row
            row['replaces'] = {'date': date or time.strftime('%Y-%m-%d'),
                               'reason': replace, 'row': raw['rows'][key]}
        added[key] = row
    raw['rows'].update(added)
    if replace is not None and added:
        raw.setdefault('reoptimized', []).append(
            {'date': date or time.strftime('%Y-%m-%d'), 'reason': replace,
             'keys': sorted(added)})
    with open(table, 'w') as fh:
        fh.write(json.dumps(raw, indent=1, sort_keys=True) + '\n')
    for key in sorted(added):
        print('replaced' if replace is not None else 'added', key)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--element')
    ap.add_argument('--basis')
    ap.add_argument('--counts', help='A1,A2,A3,B1')
    ap.add_argument('--auxbasis', help='the fit set; omitted: the element\'s '
                    'set paired with --basis')
    ap.add_argument('--boxes', default=','.join(str(b) for b in BOXES),
                    help='r_max ladder, Bohr')
    ap.add_argument('--n-start', type=int, default=N_START)
    ap.add_argument('--maxiter', type=int, default=MAXITER)
    ap.add_argument('--no-gate', action='store_true')
    ap.add_argument('--out', help='shard to write')
    ap.add_argument('--merge', nargs='*', help='shards (globs) to add to the table')
    ap.add_argument('--table', default=TABLE)
    ap.add_argument('--replace', metavar='REASON',
                    help='with --merge: replace the rows the shards name '
                         '(each must exist), recording REASON in the table')
    ap.add_argument('--machine',
                    help='the CPU (model or microarchitecture) and threads '
                         'per rank, recorded per row, e.g. "AMD EPYC zen4, 2 '
                         'threads a rank"; never a host or cluster name. '
                         'Omitted: the CPU model the system reports')
    args = ap.parse_args()
    if args.merge is not None:
        merge(sorted({p for g in args.merge for p in glob.glob(g)}), args.table,
              replace=args.replace)
        return
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    run_chain(args.element, args.basis.lower(), parse_counts(args.counts),
              tuple(float(b) for b in args.boxes.split(',')), args.n_start,
              args.maxiter, not args.no_gate, args.machine, args.out,
              args.auxbasis.lower() if args.auxbasis else None)


if __name__ == '__main__':
    main()
