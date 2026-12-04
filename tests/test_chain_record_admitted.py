"""A chain rebuilt from its record solves an admitted set as the chain it was:
it moves a failed group, a weak group and a lost branch out exactly as a
fresh chain does.

Only an admitted set (`qp_low_weight_outside`) moves an orbital out; a set
that is no admitted one keeps a failed group's solve ('qp_group_failed_kept')
and walks on a lost branch ('qp_branch_flipped'). The surface factory sets the
flag after it builds a chain of an admitted set, and a refreeze copies it, but
the record kept only the resolved window: a chain read back (a resumed walk,
a stage restarted from its store) solved its set as named. Acetylene's
Delta_u BHLYP TDA walk, read back from its checkpoint, kept a group [15, 16]
200 Newton steps short of self-consistency with pole strengths up to 4.5,
and its energy moved by up to 0.45 mHa between neighbouring geometries.

On the walk gate's production chain (formaldehyde/cc-pVDZ, the admitted set,
gas):
  - the chain and its twin read back from its record both solve an admitted
    set, and the record says so;
  - a record written before it kept the flag takes it from its caller: a
    walk's resume from the surface it replaces (`restored_surface`), a stage
    from its declaration (`Run.restored`); with no caller to say, it stays
    as named;
  - given the same planted failed group, weak group and lost lone root, the
    chain and each twin take the same decision with the same flag.
What breaks: dropping the flag from `to_record`/`from_record` (the twin keeps
the failed group and walks on the lost branch), or `adopt_admitted` on a
caller's path (an older record's twin does).
"""
import numpy as np
import pytest

from src.Base.utils.record_io import read_record, write_record
from src.gradients.gwbse.qp_set import QPGroupsDemoted
from src.properties.optimize import restored_surface, surface_from_record
from tests.photophysics_cases import production
from tests import test_qp_branch_lost_to_curve as lost_case
from tests import test_qp_group_failure_demoted as group_case


@pytest.fixture(scope='module')
def built(tmp_path_factory):
    """(run, the production chain, its record as written and read back)."""
    tmp = tmp_path_factory.mktemp('admitted')
    run, chain = production(tmp / 'store', 'gas', 'nonequilibrium')
    write_record(tmp / 'chain.json', chain.to_record())
    return run, chain, read_record(tmp / 'chain.json')


def _twin(chain, record):
    return type(chain).from_record(record, chain.mol0, chain.scf_factory,
                                   environment=chain.environment)


def _older(record):
    """`record` as written before records kept the flag."""
    return {k: v for k, v in record.items() if k != 'qp_low_weight_outside'}


@pytest.fixture(scope='module')
def twins(built):
    """{name: chain} of the chain and every chain read back from it."""
    run, chain, record = built
    old = _older(record)
    return {'fresh': chain,
            'record': _twin(chain, record),
            'older record, walk resume': restored_surface(chain, old),
            'older record, stage restart': run.restored(old)}


def test_the_record_keeps_an_admitted_set(built):
    _, chain, record = built
    assert chain.qp_low_weight_outside is True
    assert record['qp_low_weight_outside'] is True


def test_every_twin_solves_an_admitted_set(twins):
    assert {k: c.qp_low_weight_outside for k, c in twins.items()} == {
        k: True for k in twins}
    assert not any('qp_low_weight_unrecorded' in c.__dict__
                   for c in twins.values())


def test_an_older_record_with_no_caller_to_say_is_solved_as_named(built):
    _, chain, record = built
    alone = surface_from_record(_older(record), chain.mol0, chain.scf_factory,
                                environment=chain.environment)
    assert alone.qp_low_weight_outside is False
    told = surface_from_record(_older(record), chain.mol0, chain.scf_factory,
                               environment=chain.environment, admitted=True)
    assert told.qp_low_weight_outside is True


def _group_decision(admitted, monkeypatch, z=(0.84, 0.74)):
    """(failed members with their flags, or None, flags) of a planted group
    (3, 4) 200 Newton steps short of self-consistency (z: its pole
    strengths), solved on a set whose admitted flag is `admitted`."""
    stub = group_case._Chain(np.diag([0.3, 0.6]), False, admitted=admitted)
    try:
        _, names = group_case._solve(stub, monkeypatch, z=z)
    except QPGroupsDemoted as got:
        return {p: r["flag"] for p, r in got.failed.items()}, []
    return None, names


@pytest.mark.parametrize('z', [(0.84, 0.74), (0.84, 0.0066)],
                         ids=['failed group', 'weak group'])
def test_a_twin_demotes_a_group_as_the_chain_does(twins, monkeypatch, z):
    got = {k: _group_decision(c.qp_low_weight_outside, monkeypatch, z)
           for k, c in twins.items()}
    assert all(v == got['fresh'] for v in got.values()), got
    failed, names = got['fresh']
    assert sorted(failed) == [3, 4] and names == []


def test_a_twin_loses_a_lone_root_as_the_chain_does(twins):
    with np.load(lost_case.DATA) as data:
        case = {k: data[k] for k in data.files}
    got = {}
    for k, c in twins.items():
        stub = lost_case._Chain(admitted=c.qp_low_weight_outside)
        log, names = lost_case._logged(case, stub)
        got[k] = (names, [bool(e.get('lost')) for e in log])
    assert all(v == got['fresh'] for v in got.values()), got
    assert got['fresh'] == (['qp_branch_lost_to_curve'], [True])
