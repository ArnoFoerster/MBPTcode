"""The traces that scan what src/ forms see src however it was loaded.

WHAT BREAKS IF THIS FAILS. A test file whose sys.path line reads `tests/..`,
collected first, makes the process load src as `.../tests/../src/...`; a
trace that knew src frames by the plain prefix then entered none of them and
found nothing, and its test failed or passed on an empty scan, by the order
the files were collected in.

  * in a fresh process that loads src through `tests/..` first (asserted),
    `in_src` counts its frames as src, and the BSE grid adjoint's
    `BlockScan` and the ranks test's `GridScan` each find the array a src
    function holds. The row-fit trace has its own such test
    (`test_chain_row_fit::test_the_trace_knows_src_by_its_normalized_path`).

Run: python -m pytest tests/test_src_frames.py
"""
import os
import subprocess
import sys

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
#: Each scan, built to catch a (5, 3) float array, and what it finds there.
SCANS = {
    'in_src': ('from tests.src_frames import in_src\n'
               'print(in_src(root_slab.__code__))\n', 'True'),
    'BlockScan': ('from tests.test_bse_grid_adjoint import BlockScan\n'
                  'scan = BlockScan(3, 1, 5)\n'
                  'scan.run(root_slab, a, slice(0, 5), slice(0, 3), None)\n'
                  'print(sorted({k[2] for k in scan.found}))\n', '[(5, 3)]'),
    'GridScan': ('from tests.test_bse_grid_adjoint_ranks import GridScan\n'
                 'scan = GridScan(5)\n'
                 'scan.run(root_slab, a, slice(0, 5), slice(0, 3), None)\n'
                 'print(sorted({k[2] for k in scan.found}))\n', '[(5, 3)]'),
}


@pytest.mark.parametrize('scan', sorted(SCANS))
def test_a_scan_sees_src_loaded_through_tests_dotdot(scan, tmp_path):
    body, want = SCANS[scan]
    code = ('import sys\n'
            f'sys.path.insert(0, {os.path.join(REPO, "tests", "..")!r})\n'
            'from src.Base.factorization.separable_ri import root_slab\n'
            'name = root_slab.__code__.co_filename\n'
            "assert '/tests/../src/' in name, name\n"
            'import numpy as np\n'
            'a = np.ones((5, 3))\n' + body)
    out = subprocess.run([sys.executable, '-c', code], cwd=tmp_path,
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == want, out.stdout
