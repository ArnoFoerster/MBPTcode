"""The generated UCC modules the runtime imports, and how a missing or stale one is named.

Generated code is never committed: every machine writes it into src/SingleReference/CC/ucc/generated/ (gitignored)
with

    from src.CodeGeneration.ucc.generate import GenerateUCC
    GenerateUCC(UCCSpec(rank=2, bch=3, kmax=3))

A variant of the equations is a UCCSpec. Its module carries the key of the variant and GENERATOR_VERSION in its
header line `# KEY ...`; equations(spec) imports the module when that line matches, and raises ImportError naming
the GenerateUCC call otherwise, so a module written by an older generator is never used. This module imports nothing
from the generators.
"""
import importlib
import os
import sys
from dataclasses import asdict, dataclass

#: Version of the generated equations: raised whenever the generator or the commutator engine changes what a module
#: holds, so every module written before is refused until it is rewritten.
GENERATOR_VERSION = 9

GENERATED_PACKAGE = 'src.SingleReference.CC.ucc.generated'
GENERATED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'generated')

SECTORS = ('ip',)
SPINS = ('so', 'restricted')
#: 'full': every term of Hbar_M; 'ucc3': IP-UCC3, the terms of UCCSDT[M=4] through the perturbation order each block of
#: a fourth-order IP needs (src/CodeGeneration/ucc/generate.py, UCC3_*), singles as an orbital rotation (no t1)
TRUNCATIONS = ('full', 'ucc3', 'bare33')


@dataclass(frozen=True)
class UCCSpec:
    """One variant of the UCC self-energy equations.

    rank    r, the cluster rank: sigma = sum_{n <= r} (T_n - T_n^dagger)
    bch     M, the nested commutators kept in Hbar_M = sum_{m <= M} ad_sigma^m(H) / m!
    kmax    K, the highest ion class kept, (K)h(K-1)p: K = 2 is 1h + 2h1p, K = 3 adds 3h2p (Dyson form: the satellites
            2h1p and 2p1h, then 3h2p and 3p2h)
    sector  'ip', ionization
    dyson   False, the non-Dyson form: the cation matrix <I| Hbar_M - E_0 |J> of one sector; True, the attachment
            satellites and the orbital pieces of the Dyson form (CodeGeneration/ucc/dyson.py), whose removal block is
            the non-Dyson module of the same rank, bch and kmax (restricted only, kmax >= 2)
    spin    'so', spin orbitals; 'restricted', the spin blocks of a closed-shell reference (spin_blocks)
    truncation  'full', or 'ucc3' (IP-UCC3: rank 3, bch 4, kmax 3, every term filtered by perturbation order, no
            singles amplitude; the module holds energy0/2/4 and residual1, the singles condition of the rotation),
            or 'bare33' (restricted, kmax 3, non-Dyson: only the 3h2p-3h2p block of the bare Hamiltonian,
            <I| H |J> without the transform, sigma33_<pattern>; rank and bch are nominal, 2 and 2)
    """
    rank: int
    bch: int
    kmax: int
    sector: str = 'ip'
    dyson: bool = False
    spin: str = 'so'
    truncation: str = 'full'

    def __post_init__(self):
        for name in ('rank', 'bch', 'kmax'):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f'{name}={value!r}: a positive integer')
        if self.bch < 2:
            raise ValueError(f'bch={self.bch}: at least two nested commutators')
        if self.sector not in SECTORS:
            raise ValueError(f'sector={self.sector!r}: one of {SECTORS}')
        if not isinstance(self.dyson, bool):
            raise ValueError(f'dyson={self.dyson!r}: True or False')
        if self.spin not in SPINS:
            raise ValueError(f'spin={self.spin!r}: one of {SPINS}')
        if self.dyson and (self.spin != 'restricted' or self.kmax < 2):
            raise ValueError(f'dyson=True with spin={self.spin!r}, kmax={self.kmax}: the Dyson form is built on the '
                             'restricted spin blocks with satellites (kmax >= 2)')
        if self.truncation not in TRUNCATIONS:
            raise ValueError(f'truncation={self.truncation!r}: one of {TRUNCATIONS}')
        if self.truncation == 'ucc3' and (self.rank, self.bch, self.kmax, self.dyson) != (3, 4, 3, False):
            raise ValueError(f'truncation=ucc3 with rank={self.rank}, bch={self.bch}, kmax={self.kmax}, '
                             f'dyson={self.dyson}: IP-UCC3 is rank 3, bch 4, kmax 3, non-Dyson')
        if self.truncation == 'bare33' and (self.rank, self.bch, self.kmax, self.dyson, self.spin) != \
                (2, 2, 3, False, 'restricted'):
            raise ValueError(f'truncation=bare33 with rank={self.rank}, bch={self.bch}, kmax={self.kmax}, '
                             f'dyson={self.dyson}, spin={self.spin!r}: the bare 3h2p block is rank 2, bch 2, kmax 3, '
                             "non-Dyson, restricted")
        if self.bch >= 4 and self.kmax >= 3 and self.truncation == 'full':
            raise ValueError(f'bch={self.bch} with kmax={self.kmax}: not built. The 3h2p blocks of four or more nested '
                             'commutators share almost no contraction prefixes (every amplitude chain on the 3h2p '
                             'trial vector gets its own tree), so the module is out of reach; it needs intermediates '
                             'shared across those chains. Use kmax=2 at bch >= 4.')

    @property
    def ranks(self):
        """Cluster ranks of the amplitudes: 1..rank; IP-UCC3 has no singles amplitude (they are a rotation)."""
        return (2, 3) if self.truncation == 'ucc3' else tuple(range(1, self.rank + 1))

    def key(self):
        """The variant and the generator version: what a generated module must match."""
        return dict(asdict(self), generator_version=GENERATOR_VERSION)

    def key_line(self):
        """The header line of the module of this variant, the key sorted on one line."""
        return '# KEY ' + ' '.join(f'{k}={v}' for k, v in sorted(self.key().items()))

    def module_name(self):
        tail = '' if self.truncation == 'full' else f'_{self.truncation}'
        return (f"{self.sector}_ucc_{'dyson' if self.dyson else 'nondyson'}_{self.spin}"
                f"_r{self.rank}_m{self.bch}_k{self.kmax}{tail}")

    def module_path(self):
        return os.path.join(GENERATED_DIR, self.module_name() + '.py')

    def generate_call(self):
        """The call that writes this variant's module."""
        return (f'GenerateUCC(UCCSpec(rank={self.rank}, bch={self.bch}, kmax={self.kmax}, '
                f'sector={self.sector!r}, dyson={self.dyson}, spin={self.spin!r}, truncation={self.truncation!r})) '
                'from src.CodeGeneration.ucc.generate')


def spin_blocks(n_vir, n_occ, ion):
    """Stored spin patterns (vir.., occ..) of a restricted amplitude or ion vector with n_vir virtual and n_occ
    occupied labels, alpha before beta within each group: an amplitude has as many alpha virtual as alpha occupied
    labels; the ion vector (ion=True) of the alpha-hole cation (M_s = -1/2) has one alpha occupied label more."""
    out = []
    for kv in range(n_vir + 1):
        ko = kv + 1 if ion else kv
        if ko <= n_occ:
            out.append('a' * kv + 'b' * (n_vir - kv) + 'a' * ko + 'b' * (n_occ - ko))
    return out


def attachment_blocks(K):
    """Stored spin patterns (vir.., occ..) of the class-K vector s_K(a_1..a_K, i_1..i_{K-1}) of the alpha-particle anion
    (M_s = +1/2): one alpha virtual label more than alpha occupied labels, alpha before beta within each group."""
    return ['a' * kv + 'b' * (K - kv) + 'a' * (kv - 1) + 'b' * (K - kv) for kv in range(1, K + 1)]


def same_spin_groups(pattern, n_vir):
    """Antisymmetric axis groups of a spin block: the runs of equal spin among its virtual and its occupied axes."""
    out = []
    for lo, hi in ((0, n_vir), (n_vir, len(pattern))):
        for s in 'ab':
            g = tuple(k for k in range(lo, hi) if pattern[k] == s)
            if g:
                out.append(g)
    return out


def module_key_line(path):
    """The `# KEY ...` line of a generated module, None when the file or the line is missing."""
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        for line in fh:
            if not line.startswith('#'):
                return None
            if line.startswith('# KEY '):
                return line.rstrip('\n')
    return None


def is_current(spec):
    """Whether the module of spec exists and was written for this variant by this generator version."""
    return module_key_line(spec.module_path()) == spec.key_line()


def equations(spec):
    """The generated module of spec. Raises ImportError naming the GenerateUCC call when it is missing or was
    written for another key (an older generator version)."""
    if not is_current(spec):
        found = module_key_line(spec.module_path())
        state = 'missing' if found is None else f'stale ({found[2:]})'
        raise ImportError(f'UCC equations {spec.module_name()} are {state}; write them with {spec.generate_call()}')
    name = f'{GENERATED_PACKAGE}.{spec.module_name()}'
    module = sys.modules.get(name)
    if module is not None and getattr(module, 'UCC_KEY', None) == spec.key_line():
        return module
    importlib.invalidate_caches()
    module = importlib.reload(module) if module is not None else importlib.import_module(name)
    if getattr(module, 'UCC_KEY', None) != spec.key_line():
        raise ImportError(f'{name}: imported module does not carry the key {spec.key_line()[2:]}')
    return module
