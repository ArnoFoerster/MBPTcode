"""The quasiparticle scheme is A_sw unless another is named, for the command
line (gas phase and every medium) and the library alike.

A_sw is the pole model's residues ('sop'), the near-degenerate groups solved
as one quasiparticle Hamiltonian each, and the switched pairs between them at
QP_SWITCH. The diagonal scheme D is reached only by naming it: QP_SCHEME_D in
the library, --no-qp-hamiltonian on the command line. A residue route that
cannot carry a part of A_sw is refused until that part is named off.

Formaldehyde/cc-pVDZ declarations and H2/cc-pVDZ Hartree-Fock on the G1 grid;
nothing is solved.
"""
import pytest
from pyscf import gto

from src.Base.numerics.constants import QP_MODE_A_RESUMED, QP_SWITCH
from src.Base.numerics.numerics import (QP_SCHEME_D, Numerics, QPNumerics,
                                        qp_scheme_name)
from src.Base.factorization.separable_ri import resolve_isdf_grid
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.gradients.gwbse.surface_factory import dispatch_table, resolve_residues
from src.photophysics import cli
from tests.photophysics_cases import argv, declaration
from tests.reference_scf import rhf_df_differentiable_checked

A_SW = ('sop', True, QP_SWITCH)
TOLUENE = ('--environment', 'toluene', '--relaxed-solvation', 'equilibrium')


def scheme(qp):
    return (qp.residue_route, qp.hamiltonian, qp.switch)


def test_the_library_default_is_a_sw():
    assert scheme(Numerics().qp) == A_SW
    assert scheme(QPNumerics()) == A_SW


def test_d_is_named():
    d = QPNumerics(**QP_SCHEME_D)
    assert (d.hamiltonian, d.switch) == (False, None)
    assert Numerics(qp=QP_SCHEME_D).identity() != Numerics().identity()


def test_the_factory_default_residues_are_the_numerics_default():
    """`potential_energy_surface(residues=None)`: the pole model on a row
    that takes residues, none on a row that does not."""
    for row in dispatch_table():
        got = resolve_residues(None, row)
        assert got == ('sop' if row.reads_residues else None), row.key()


def test_the_gas_command_line_default_is_a_sw():
    gas = declaration()
    assert gas.environment == 'gas'
    assert scheme(gas.numerics.qp) == A_SW


def test_every_medium_takes_the_same_default():
    """The solvent path declares what it declared before: scheme B had A_sw
    by default already; scheme A now has it too, as the gas phase."""
    for extra in (('--solvent-scheme', 'scheme-a'),
                  ('--solvent-scheme', 'scheme-b-eq', '--scf', 'df',
                   '--qp-states', 'admitted')):
        assert scheme(declaration(*TOLUENE, *extra).numerics.qp) == A_SW


def test_the_command_line_names_d_and_the_groups_alone():
    d = declaration('--no-qp-hamiltonian').numerics.qp
    assert (d.residue_route, d.hamiltonian, d.switch) == ('sop', False, None)
    a = declaration('--no-qp-switch').numerics.qp
    assert (a.hamiltonian, a.switch) == (True, None)
    own = declaration('--qp-switch', '0.02', '0.2').numerics.qp
    assert (own.hamiltonian, own.switch) == (True, (0.02, 0.2))


@pytest.mark.parametrize('extra', [('--no-qp-hamiltonian', '--qp-switch',
                                    '0.02', '0.2'),
                                   ('--no-qp-switch', '--qp-switch', '0.02',
                                    '0.2')])
def test_the_command_line_refuses_two_schemes(extra):
    with pytest.raises(SystemExit, match='take one'):
        declaration(*extra)


@pytest.fixture(scope='module')
def h2():
    return gto.M(atom='H 0 0 0; H 0 0 0.74', basis='cc-pvdz', verbose=0)


def chain_of(h2, **qp):
    counts = resolve_isdf_grid('G1', 'cc-pvdz', ['H'])[0]
    return ExcitedStateChain(
        h2, rhf_df_differentiable_checked,
        numerics=Numerics(isdf={'counts': counts}, qp=qp,
                          quadrature={'ntau_w': 14}, bse={'nroots': 2}))


def test_a_chain_takes_a_sw_unless_d_is_named(h2):
    assert scheme(chain_of(h2).settings.qp) == A_SW
    d = chain_of(h2, **QP_SCHEME_D, residue_route='explicit')
    assert (d.residue_route, d.qp_hamiltonian, d.qp_switch) == (
        'explicit', False, None)


@pytest.mark.parametrize('route', ['explicit', 'laplace'])
def test_a_route_without_the_switched_pairs_is_refused_until_named(h2, route):
    with pytest.raises(ValueError, match='--no-qp-switch'):
        chain_of(h2, residue_route=route)
    with pytest.raises(ValueError, match='the groups alone'):
        chain_of(h2, residue_route=route, switch=None)
    assert not chain_of(h2, residue_route=route, **QP_SCHEME_D).qp_hamiltonian


def test_the_continuation_is_refused_until_d_is_named(h2):
    with pytest.raises(ValueError, match='--no-qp-hamiltonian'):
        chain_of(h2, residue_route='pade')


def test_the_scheme_is_named_in_words():
    assert qp_scheme_name(QPNumerics()) == 'A_sw'
    assert qp_scheme_name(QPNumerics(**QP_SCHEME_D)) == 'D (diagonal)'
    assert qp_scheme_name(QPNumerics(switch=None)).startswith('A (')
    assert 'continuation' in qp_scheme_name(
        QPNumerics(residue_route='pade', **QP_SCHEME_D))
    assert 'window' in qp_scheme_name(QPNumerics(offdiagonal=2.0,
                                                 switch=None))


@pytest.mark.parametrize('extra, said', [((), 'A_sw'),
                                         (('--no-qp-hamiltonian',), 'D '),
                                         (('--residues', 'pade',
                                           '--qp-states', 'admitted',
                                           '--no-qp-hamiltonian'),
                                          'the continuation')])
def test_a_run_logs_the_scheme_it_uses(tmp_path, monkeypatch, capsys,
                                      extra, said):
    """The command line says which scheme a run takes before any stage."""
    monkeypatch.setattr(cli, 'run_tadf', lambda *a, **k: None)
    assert cli.main(argv(*extra, out=tmp_path)) == 0
    line = [s for s in capsys.readouterr().out.splitlines()
            if 'quasiparticle scheme:' in s]
    assert len(line) == 1 and line[0].split('quasiparticle scheme: ')[1] \
        .startswith(said)


#: Identities written before A_sw was the default: the diagonal scheme on the
#: explicit residues (then the default object's) and A_sw named in full.
D_EXPLICIT_IDENTITY = '3ca130fbfb2c0753f8aae6d72ac4006ad505735ced90e56b27b7cfe6d56e5d6b'
A_SW_IDENTITY = 'a73300b5c5681d4c10e647256712a44c7a3435a805233da7bae3e0e0084aa375'


def test_a_scheme_named_keeps_the_identity_written_before():
    """A record of either scheme resumes: the switched pairs off are dropped
    from the identity as they were while None was the default, and on they
    are named, as they were. The A_sw identity written then is mode A's,
    which its record resumes in; the default, mode B, names its own."""
    d = Numerics(qp={'residue_route': 'explicit', **QP_SCHEME_D})
    assert d.identity() == D_EXPLICIT_IDENTITY
    a_sw = Numerics(qp={'residue_route': 'sop', 'hamiltonian': True,
                        'switch': QP_SWITCH,
                        'offdiagonal_at': QP_MODE_A_RESUMED})
    assert a_sw.identity() == A_SW_IDENTITY != Numerics().identity()


def test_a_record_without_the_scheme_reads_the_diagonal_one():
    """A record written before the switched pairs, the quasiparticle
    Hamiltonian or a residue route were recorded was computed on D with the
    explicit residues, and reads back so."""
    record = Numerics(qp={'residue_route': 'explicit',
                          **QP_SCHEME_D}).to_record()
    for name in ('switch', 'hamiltonian', 'residue_route'):
        del record['qp'][name]
    read = Numerics.from_record(record)
    assert scheme(read.qp) == ('explicit', False, None)
    assert read.identity() == D_EXPLICIT_IDENTITY


def test_the_offdiagonal_window_alone_takes_no_switched_pairs():
    """--qp-offdiagonal without --qp-switch names the window scheme, whose
    pairs couple whole: the switched pairs are off, not refused."""
    from src.photophysics import cli
    from tests.photophysics_cases import argv
    args = cli.parser().parse_args(argv('--residues', 'sop',
                                        '--qp-offdiagonal'))
    assert cli.qp_scheme_of(args) == {'switch': None}
