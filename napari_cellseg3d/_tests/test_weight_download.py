import os

import pytest

from napari_cellseg3d.code_models.workers_utils import WeightsDownloader
from napari_cellseg3d.utils import (
    PACKAGE_PRETRAINED_DIR,
    WEIGHTS_DIR_ENV_VAR,
    get_pretrained_weights_dir,
)


@pytest.mark.skipif(
    os.getenv("CI") == "true",
    reason="This test causes CI to freeze",
)
def test_weight_download():
    downloader = WeightsDownloader()
    result_path = downloader.download_weights("test", "test.pth")

    assert result_path == get_pretrained_weights_dir() / "test.pth"
    assert result_path.is_file()


@pytest.mark.skipif(
    os.getenv("CI") == "true",
    reason="This test causes CI to freeze",
)
def test_weight_download_custom_dir(monkeypatch, tmp_path):
    weights_dir = tmp_path / "not_yet_created"
    monkeypatch.setenv(WEIGHTS_DIR_ENV_VAR, str(weights_dir))

    result_path = WeightsDownloader().download_weights("test", "test.pth")

    assert result_path == weights_dir.resolve() / "test.pth"
    assert result_path.is_file()
    # URL list stays in the package
    assert not (weights_dir / "pretrained_model_urls.json").exists()


def test_existing_weights_in_custom_dir_skip_download(monkeypatch, tmp_path):
    monkeypatch.setenv(WEIGHTS_DIR_ENV_VAR, str(tmp_path))
    existing = tmp_path / "test.pth"
    existing.touch()

    assert (
        WeightsDownloader().download_weights("test", "test.pth") == existing.resolve()
    )


def test_deprecated_config_weights_dir(monkeypatch, tmp_path):
    monkeypatch.setenv(WEIGHTS_DIR_ENV_VAR, str(tmp_path))
    with pytest.deprecated_call():
        from napari_cellseg3d.config import PRETRAINED_WEIGHTS_DIR

    assert str(tmp_path.resolve()) == PRETRAINED_WEIGHTS_DIR


def test_weights_dir_env_var(monkeypatch, tmp_path):
    monkeypatch.delenv(WEIGHTS_DIR_ENV_VAR, raising=False)
    assert get_pretrained_weights_dir() == PACKAGE_PRETRAINED_DIR

    monkeypatch.setenv(WEIGHTS_DIR_ENV_VAR, "")
    assert get_pretrained_weights_dir() == PACKAGE_PRETRAINED_DIR

    monkeypatch.setenv(WEIGHTS_DIR_ENV_VAR, str(tmp_path))
    assert get_pretrained_weights_dir() == tmp_path.resolve()
