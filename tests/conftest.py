import pytest

from amlguard.datagen import generate
from amlguard.pipeline import run


@pytest.fixture(scope="session")
def small_ds():
    return generate(n_customers=12_000, n_tx=350_000, days=180, seed=3, case_rate=0.006)


@pytest.fixture(scope="session")
def small_run(small_ds, tmp_path_factory):
    out = tmp_path_factory.mktemp("out")
    m = run(str(out), ds=small_ds, verbose=False)
    return m, out


@pytest.fixture()
def db_copy(small_run, tmp_path):
    """A private copy of the case database, so tests that change it do not interfere."""
    import shutil
    _, out = small_run
    dst = tmp_path / "copy.db"
    shutil.copy(out / "amlguard.db", dst)
    return dst, out
