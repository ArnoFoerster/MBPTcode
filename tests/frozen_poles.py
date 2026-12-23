"""The pole model one GW-BSE chain froze, handed to another.

Two chains that realize one calculation differently (the row fit against the
replicated one) are compared on one frozen pole model: the vector fit that
places the poles is not continuous in the data it reads, so poles fitted by
each chain hide the difference the test measures.

The model is every pole-related field of `FrozenConventions`; a field added
there fails `frozen_poles` until it is listed here, since a chain handed part
of the model computes another self-energy without a word.
"""
import dataclasses
import re

from src.gradients.gwbse.conventions import FrozenConventions

#: Handed over: each orbital's poles, their discrete shape, the poles each
#: column of the data keeps residue on (without them a chain fits every pole
#: on every column), and the common poles of each group of the quasiparticle
#: Hamiltonian.
HANDED = ('sop_poles', 'sop_pattern', 'sop_active', 'group_poles')
#: Frozen with the off-diagonal window, which each chain opens itself: a chain
#: that holds these is refused.
OF_THE_WINDOW = ('qp_offdiagonal_poles', 'qp_offdiagonal_active')


def pole_fields():
    """The names of the pole-related fields of `FrozenConventions`."""
    return {f.name for f in dataclasses.fields(FrozenConventions)
            if re.search('pole|sop|active', f.name)}


def frozen_poles(chain):
    """{field: {orbital or group: its value}} of the HANDED fields of `chain`."""
    unlisted = pole_fields() ^ {*HANDED, *OF_THE_WINDOW}
    assert not unlisted, f'pole fields to hand over or to name here: {sorted(unlisted)}'
    held = {name: getattr(chain.conventions, name) for name in pole_fields()}
    assert not any(held[name] for name in OF_THE_WINDOW), \
        'the poles of an off-diagonal window are not handed over'
    return {name: {k: v.copy() for k, v in (held[name] or {}).items()}
            for name in HANDED}


def hold_poles(chain, poles):
    """`chain` with the pole model `poles` (`frozen_poles` of another chain on
    the same mean field), before its first evaluation, which then fits none."""
    for name, held in poles.items():
        if held:
            setattr(chain.conventions, name,
                    {k: v.copy() for k, v in held.items()})
    return chain


def same_poles(a, b):
    """Whether two `frozen_poles` hold the same model, value for value."""
    def plain(held):
        return {k: v if isinstance(v, dict) else v.tolist()
                for k, v in held.items()}
    return all(plain(a[name]) == plain(b[name]) for name in HANDED)
