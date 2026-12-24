"""An `ExcitedStateChain` built without a molecule, for tests that drive one
of its parts (state following, the quasiparticle set, the adaptive selection)
on planted inputs.

`chain_standin` sets every field `ExcitedStateChain.__init__` declares that
needs no molecule or mean field, to the value `__init__` gives it, so a field
added there is added here once instead of in each test's stand-in. The test
passes what its part reads (`nocc`, `track`, `mf0`, ...) as keywords.
`test_chain_standin.py` fails when `__init__` gains a field this list lacks.
"""
from src.Base.numerics.numerics import Numerics
from src.SingleReference.LinearResponse.davidson import DavidsonWarmStart
from src.gradients.evaluation import GeometryCache
from src.gradients.gwbse.conventions import FrozenConventions
from src.gradients.gwbse.excited_state import ExcitedStateChain

#: Fields of `ExcitedStateChain.__init__` computed from the mean field; a
#: stand-in that needs one passes it.
MEAN_FIELD_FIELDS = ('is_ks', 'gap', 'w_grid', 'qp_low_weight_outside')


def standin_fields():
    """The fields `chain_standin` sets, with `__init__`'s values (fresh
    containers on every call)."""
    return dict(
        settings=Numerics(), timer=None,
        spin='singlet', state=0, bse_tda=False,
        qp_continued=None,
        conventions=FrozenConventions(), resolved_view=None,
        followed=None, anchor=None, evaluations=GeometryCache(),
        follow_log=[], follow_coords=[], anchor_follow=None,
        qp_branch_log=[], qp_refit_orbitals=set(), qp_hamiltonian_log=[],
        casida_log=[], numerical_flag_log=[],
        davidson_solves=[], davidson_warm_start=DavidsonWarmStart(),
        selection_owner=object())


def chain_standin(**fields):
    """An `ExcitedStateChain` with `__init__`'s molecule-free fields, then
    `fields` on top."""
    chain = ExcitedStateChain.__new__(ExcitedStateChain)
    # setattr, not the instance dict: some names (`nroots`, `track`, ...)
    # are properties whose setters store the value elsewhere
    for name, value in {**standin_fields(), **fields}.items():
        setattr(chain, name, value)
    return chain
