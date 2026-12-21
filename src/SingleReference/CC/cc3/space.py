"""The DF space of the EE-CC3 family with the models' kernels and term lists (dfbase.space.DFSpace takes them from a
subclass; this is that subclass): the CCSD singles and doubles term lists (ccsd.model.TERMS), the RI-CC2 kernel
(cc2.kernel.CC2Fold), the RI-CCSD kernel (ccsd.kernel.CCSDKernel) and the batched triples (cc3.triples: TriplesPass,
TriplesCorrection, T3Cache). Every space the family solves on is an EESpace (or mlcc.multilevel.MultilevelSpace)."""
from src.SingleReference.CC.cc2.kernel import CC2Fold
from src.SingleReference.CC.cc3.triples import T3Cache, TriplesCorrection, TriplesPass
from src.SingleReference.CC.ccsd.kernel import CCSDKernel
from src.SingleReference.CC.ccsd.model import TERMS
from src.SingleReference.CC.dfbase.space import DFSpace


class EESpace(DFSpace):
    """One orbital space and spin of the DF EE-CC3 family (dfbase.space.DFSpace) with the family's kernels."""
    TERMS = TERMS
    CC2_KERNEL = CC2Fold
    CCSD_KERNEL = CCSDKernel
    TRIPLES_PASS = TriplesPass
    TRIPLES_CORRECTION = TriplesCorrection
    T3_CACHE = T3Cache
