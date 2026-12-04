"""Optimize, gate and ship ISDF atomic-grid radii: one row of the radii table per
(element, basis, counts).

The recipe, the one every gated row of `optimized_radii.json` records:

  * the search (`search_atomic_radii`): 8 radial starting shapes, L-BFGS-B
    on log radii with the analytic gradient of the fit error
    (`src.gradients.isdf_radii_search`), in a box of r_max Bohr;
  * a box ladder, narrow to wide (5, 8, 12, 16, 20 by default), each box
    seeded with the best-by-fit grid of the box before, so a wider box never
    returns a worse fit than one it contains;
  * the gate in every box: among that box's local minima, the one with the
    smallest exchange-energy error |dE_x| per atom of ISDF-K against DF-K on
    a probe molecule holding the element (the fit error does not predict
    exchange: two carbon grids at 4.50e-04 differ 2.4x in |dE_x| on benzene);
  * the row: across boxes, the box whose gated grid has the smallest probe
    error (`selection.by = exchange_probe_across_r_max`), the other boxes
    kept under `selection.rejected`.

A probe's other elements take their own best-by-fit grid from the same
search in their default box (`separable_ri.search_r_max`), so a score
isolates the target element's radii. Probes are aromatic where the element
admits it (a ring carries several times the per-atom exchange error of an
isolated double bond), hydrides otherwise.

One chain (element, basis, counts, every box) writes one JSON shard;
`--merge` folds shards into the table, adding new keys only and leaving
every existing row byte-identical.

    python tools/isdf_grid/optimize_radii_table.py --element Se \\
        --basis def2-tzvpp --counts 40,25,15,5 --out shards/Se.json
    python tools/isdf_grid/optimize_radii_table.py --merge shards/*.json

Runs from any directory. The result depends on the BLAS, the thread count
and the machine (the descent is sensitive to the last digits of the
gradient), so a farm fixes them and a shard records them.
"""
import argparse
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

from src.Base.basis.ri_fallback import element_auxbasis, paired_auxbasis  # noqa: E402
from src.Base.factorization.isdf_jk import ISDFJK  # noqa: E402
from src.Base.factorization.separable_ri import (  # noqa: E402
    RADII_TABLE_SCHEMA, SHELL_ORDER, atomic_points, fit_settings,
    flat_from_radii, radii_from_flat, require_grid, search_r_max, shipped_key,
    start_radii, write_json_atomic)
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
        self.aux = paired_auxbasis(basis)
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
        """|dE_x| in mHa per atom with the target element on `radii`."""
        jk = ISDFJK(self.mol, auxbasis=self.aux,
                    radii={**self.others, self.element: radii},
                    check_tol=None, progress=False)
        return exchange_error(jk, self.dm) * 1e3 / self.mol.natm


def search_atomic_radii(element, basis, auxbasis, counts, r_max, n_start=8,
                        r_min=0.05, maxiter=200, seed_radii=None, origin=False,
                        numerics=None):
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

    def decode(x):
        return radii_from_flat(np.clip(x, np.log(r_min), np.log(r_max)), counts)

    def objective_and_grad(x):
        radii = decode(x)
        try:
            e, P = fit_error_coulomb_grad(
                atom, auxatom, atomic_points(radii, origin=origin),
                numerics=numerics)
        except np.linalg.LinAlgError:          # cho_factor on a collapsed grid
            return COLLAPSED, np.zeros_like(x)
        dr = atomic_radii_adjoint(radii, P, origin=origin)
        # the variables are log radii, so dE/dln r = r dE/dr
        return e, np.concatenate([dr[n] * np.atleast_1d(radii[n])
                                  for n in SHELL_ORDER if n in radii])

    seeds = [] if seed_radii is None else (
        [seed_radii] if isinstance(seed_radii, dict) else list(seed_radii))
    # n_start=0 with seeds runs the seeds alone, in the order given
    starts = [flat_from_radii(start_radii(counts, r_min, r_max, k))
              for k in range(n_start if seeds else max(1, n_start))]
    for seed in seeds:
        starts.append(flat_from_radii(
            {k: np.clip(np.asarray(v, float), r_min, r_max)
             for k, v in seed.items()}))
    bounds = [(np.log(r_min), np.log(r_max))] * sum(counts.values())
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
            'maxiter': int(maxiter), 'n_start': int(n_start),
            'r_max': float(r_max), 'r_min': float(r_min),
            'regularization': regularization, 'seed': 0, 'step': 0.35,
            'temperature': 0.5}


def exchange_error(jk, dm=None):
    """max |E_x(ISDF-K) - E_x(DF-K)| in Ha over the densities: `dm`, or a
    bare atom's guess densities (`ISDFJK.probe_densities`), E_x = -1/4
    tr(D K) for a closed-shell D. The DF-K reference stores the three-index
    tensor, so this scores grids on small probe molecules only."""
    if not jk.built:
        jk.build()
    dms = jk.probe_densities() if dm is None else {'dm': dm}
    ref = df.DF(jk.mol, auxbasis=jk.auxmol.basis)
    ref.build()
    nao = jk.mol.nao_nr()
    worst = 0.0
    for d in dms.values():
        d = np.asarray(d).reshape(-1, nao, nao)[0]
        k_ref = ref.get_jk(d, hermi=1, with_j=False)[1]
        k = jk.get_jk(d, hermi=1, with_j=False)[1]
        worst = max(worst, abs(-0.25 * np.einsum('ij,ji->', k, d)
                               + 0.25 * np.einsum('ij,ji->', k_ref, d)))
    return float(worst)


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
              maxiter=MAXITER, gate=True, machine=None, out=None):
    """Every box of the ladder for one (element, basis, counts): its
    candidates' fit errors and probe errors, and the gated and best-by-fit
    grids, each box seeded from the one before. With `out`, the shard is
    written after every box and a run finds the boxes already there and goes
    on from the last of them, seeded from its best fit."""
    aux = element_auxbasis(element, basis, paired_auxbasis(basis))
    shard = {'element': element, 'basis': basis, 'auxbasis': aux,
             'counts': counts, 'n_start': n_start, 'maxiter': maxiter,
             'r_min': R_MIN, 'gated': gate, 'probe': None, 'boxes': [],
             'settings': search_settings(0.0, n_start, R_MIN, maxiter),
             'provenance': {'machine': machine or cpu_model(),
                            'threads': os.environ.get('OMP_NUM_THREADS'),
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
    probe = Probe(element, basis, counts, n_start, maxiter) if gate and todo else None
    if probe is not None:
        shard['probe'] = probe.name
    for box in todo:
        t0 = time.time()
        _, best_fit, cands = search_atomic_radii(
            element, basis, aux, counts, box, n_start=n_start, r_min=R_MIN,
            maxiter=maxiter, seed_radii=seed)
        fits = [f for _, f in cands]
        scores = [probe.k_error(r) for r, _ in cands] if gate else None
        chosen = int(np.argmin(scores)) if gate else int(np.argmin(fits))
        by_fit = int(np.argmin(fits))
        shard['boxes'].append({
            'r_max': box, 'seeded': seed is not None,
            'candidates': [{'fit_error': f,
                            'score_mHa_per_atom': (None if not gate
                                                   else scores[i])}
                           for i, f in enumerate(fits)],
            'chosen': chosen, 'best_by_fit': by_fit,
            'radii': as_lists(cands[chosen][0]),
            'best_fit_radii': as_lists(cands[by_fit][0]),
            'seconds': time.time() - t0})
        print(f'{element:2s} {basis} {points(counts)} pts r_max {box:4.1f}: '
              f'best fit {best_fit:.3e}, chosen fit {fits[chosen]:.3e}'
              + ('' if not gate else f' |dE_x| {scores[chosen]:.3e} mHa/atom')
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
    key = ((lambda e: e['score_mHa_per_atom']) if gated
           else (lambda e: e['fit_error']))
    win = min(range(len(boxes)), key=lambda j: key(chosen_entries[j]))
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


def merge(paths, table=TABLE):
    """Add the shards' rows to the table; an existing key is refused."""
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
        if key in raw['rows'] or key in added:
            raise SystemExit(f'{key} is already in the table ({path}); a merge '
                             f'adds rows and never replaces one')
        added[key] = row
    raw['rows'].update(added)
    with open(table, 'w') as fh:
        fh.write(json.dumps(raw, indent=1, sort_keys=True) + '\n')
    for key in sorted(added):
        print('added', key)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--element')
    ap.add_argument('--basis')
    ap.add_argument('--counts', help='A1,A2,A3,B1')
    ap.add_argument('--boxes', default=','.join(str(b) for b in BOXES),
                    help='r_max ladder, Bohr')
    ap.add_argument('--n-start', type=int, default=N_START)
    ap.add_argument('--maxiter', type=int, default=MAXITER)
    ap.add_argument('--no-gate', action='store_true')
    ap.add_argument('--out', help='shard to write')
    ap.add_argument('--merge', nargs='*', help='shards (globs) to add to the table')
    ap.add_argument('--table', default=TABLE)
    ap.add_argument('--machine',
                    help='the CPU (model or microarchitecture) and threads '
                         'per rank, recorded per row, e.g. "AMD EPYC zen4, 2 '
                         'threads a rank"; never a host or cluster name. '
                         'Omitted: the CPU model the system reports')
    args = ap.parse_args()
    if args.merge is not None:
        merge(sorted({p for g in args.merge for p in glob.glob(g)}), args.table)
        return
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    run_chain(args.element, args.basis.lower(), parse_counts(args.counts),
              tuple(float(b) for b in args.boxes.split(',')), args.n_start,
              args.maxiter, not args.no_gate, args.machine, args.out)


if __name__ == '__main__':
    main()
