from pathlib import Path

import pytest

from polarization.data.download import fetch


def test_verified_replacement(tmp_path: Path) -> None:
    """Keep the Previous File Until the Replacement Passes Verification."""
    path = tmp_path / "release"
    path.write_bytes(b"old")

    def verify(pending: Path) -> None:
        assert path.read_bytes() == b"old"

        if pending.read_bytes() != b"new":
            raise ValueError("Invalid Release")

    with pytest.raises(ValueError, match="Invalid Release"):
        fetch(b"bad", path, verify)

    assert list(tmp_path.iterdir()) == [path]
    fetch(b"new", path, verify)
    assert path.read_bytes() == b"new"
