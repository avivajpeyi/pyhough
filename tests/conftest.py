from pathlib import Path
import shutil

import pytest

HERE = Path(__file__).resolve().parent


@pytest.fixture
def outdir():
    """Return a writable output directory stored under tests/out_tests."""
    outdir = HERE / "out_tests"
    outdir.mkdir(exist_ok=True)

    for child in outdir.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()

    return outdir
