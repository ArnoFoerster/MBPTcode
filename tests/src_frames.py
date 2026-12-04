"""Which frames a test's trace counts as MBPTcode's own: code under src/,
known by its file's normalized name. A test file whose sys.path line reads
`tests/..`, collected first, loads src as `.../tests/../src/...`; that is
still src."""
import os

#: The package a trace enters, normalized and ending in a separator.
SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(
    __file__))), 'src') + os.sep


def in_src(code):
    """Whether the code object `code` (a frame's `f_code`) lives under src/."""
    return os.path.normpath(code.co_filename).startswith(SRC)
