import os

import pytest

from napari_cellseg3d.code_models.workers_utils import (
    PRETRAINED_WEIGHTS_DIR,
    WeightsDownloader,
)


@pytest.mark.skipif(
    os.getenv("CI") == "true",
    reason="This test causes CI to freeze",
)
def test_weight_download():
    downloader = WeightsDownloader()
    downloader.download_weights("test", "test.pth")
    result_path = PRETRAINED_WEIGHTS_DIR / "test.pth"

    assert result_path.is_file()


def test_weights_dir_env_var(monkeypatch, tmp_path):
    from napari_cellseg3d.utils import (
        BUNDLED_PRETRAINED_DIR,
        WEIGHTS_DIR_ENV_VAR,
        get_pretrained_weights_dir,
    )

    monkeypatch.delenv(WEIGHTS_DIR_ENV_VAR, raising=False)
    assert get_pretrained_weights_dir() == BUNDLED_PRETRAINED_DIR

    monkeypatch.setenv(WEIGHTS_DIR_ENV_VAR, str(tmp_path))
    assert get_pretrained_weights_dir() == tmp_path.resolve()
