"""Scheme B's state models solve every SCF in the run's count of orbitals.

Scheme B declares no span cut, but pyscf drops the near-null overlap
directions inside each SCF. The run counts that cut once, at its input
geometry (`chain.span_choice`), and every mean field of the run keeps that
count; the loop's state models take it too, so the count of orbitals cannot
change between the geometries of a walk.

Formaldehyde/cc-pVDZ in toluene, scheme-B; nothing is solved.
"""
from src.photophysics import chain
from tests.photophysics_cases import declaration, run_in

SCHEME_B = ('--environment', 'toluene', '--relaxed-solvation', 'equilibrium',
            '--solvent-scheme', 'scheme-b-eq', '--scf', 'df',
            '--qp-states', 'admitted')


def test_the_loop_states_keep_the_runs_count(tmp_path, monkeypatch):
    run = run_in(tmp_path, declaration(*SCHEME_B))
    run.__dict__['span'] = {'cut': 1e-6, 'n_kept': 40, 'nao': 48,
                            'by': 'pyscf'}
    seen = []
    factory = chain.mean_field_factory

    def recording(*args, **kwargs):
        seen.append(kwargs['span'])
        return factory(*args, **kwargs)

    monkeypatch.setattr(chain, 'mean_field_factory', recording)
    run.loop_states({'singlet': 0, 'triplet': 0})
    assert seen == [(40, 1e-6, 'pyscf')]


def test_a_run_in_the_full_basis_stays_there(tmp_path, monkeypatch):
    run = run_in(tmp_path, declaration(*SCHEME_B))
    run.__dict__['span'] = {'cut': None, 'n_kept': None, 'nao': 48}
    seen = []
    factory = chain.mean_field_factory

    def recording(*args, **kwargs):
        seen.append(kwargs['span'])
        return factory(*args, **kwargs)

    monkeypatch.setattr(chain, 'mean_field_factory', recording)
    run.loop_states({'singlet': 0, 'triplet': 0})
    assert seen == [(None, None)]
