from collections.abc import Callable, Mapping
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx


def sha256(path: Path) -> str:
    """Hash a Cached File Without Loading It Into Memory."""
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def fetch(
    url: str | bytes,
    path: Path,
    verify: Callable[[Path], None],
    *,
    params: Mapping[str, str] | None = None,
) -> None:
    """Cache a URL or Prepared Payload Only After Verification."""
    path.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=path.parent) as work:
        temp = Path(work) / path.name

        if isinstance(url, bytes):
            temp.write_bytes(url)
        else:
            with httpx.stream(
                "GET",
                url,
                params=params,
                follow_redirects=True,
                timeout=120,
            ) as response:
                response.raise_for_status()

                with temp.open("wb") as output:
                    for chunk in response.iter_bytes(1024**2):
                        output.write(chunk)

        verify(temp)
        temp.replace(path)
