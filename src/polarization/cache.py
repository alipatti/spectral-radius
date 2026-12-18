"""Cache Real-Data Fits by Source, Data, and Code Version.

The jackknife refits the first stage and the group means once per replicate,
so a real-data fit takes minutes. A fit is stored under a key that hashes the
survey tables, the spec, and every module that shapes the fit, so a change to
any of them refits. Output-only modules are left out of the key.
"""

import pickle
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from loguru import logger

from polarization.data.survey import Survey
from polarization.estimators.groups import (
    GroupFits,
    SeparatedGroupError,
    fit_groups,
)
from polarization.estimators.two_stage import TwoStageFit
from polarization.specification import Spec, fit, prepare

CACHE = Path("cache/fits")
PACKAGE = Path(__file__).parent
OUTPUT_ONLY = frozenset(
    {
        "__main__.py",
        "cache.py",
        "ellipses.py",
        "figures.py",
        "latent.py",
        "reporting.py",
    }
)


def _frame_bytes(survey: Survey) -> bytes:
    buffer = BytesIO()

    for frame in (survey.respondents, survey.items, survey.responses, survey.groups):
        frame.write_ipc(buffer)

    return buffer.getvalue()


def fingerprint(survey: Survey, spec: Spec) -> str:
    """Hash the Survey, the Spec, and the Code Behind a Fit."""
    digest = sha256(_frame_bytes(survey))
    digest.update(bytes([survey.census]))
    digest.update(repr(spec).encode())

    for path in sorted(PACKAGE.rglob("*.py")):
        if path.name not in OUTPUT_ONLY:
            digest.update(path.relative_to(PACKAGE).as_posix().encode())
            digest.update(path.read_bytes())

    return digest.hexdigest()[:16]


def cached_fit(
    source: str,
    survey: Survey,
    spec: Spec,
    rng: np.random.Generator,
    cache: Path = CACHE,
) -> tuple[TwoStageFit, GroupFits]:
    """Fit Both Stages and Every Estimable Grouping's Means, or Load Them From the Cache.

    The generator's state after the fit is stored too, so draws that follow
    match a fresh fit's.
    """
    path = cache / f"{source}-{fingerprint(survey, spec)}.pkl"

    if path.is_file():
        logger.info(f"Loading Cached Fit {path}")
        result, groups, state = pickle.loads(path.read_bytes())
        rng.bit_generator.state = state
        return result, groups

    result = fit(survey, spec, rng)
    prepared = prepare(survey, spec)
    groups = {}

    for grouping in prepared.groupings:
        try:
            groups[grouping] = fit_groups(prepared, result.first_stage, grouping)
        except SeparatedGroupError as error:
            logger.warning(f"Skipping the {grouping!r} Cut: {error}")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps((result, groups, rng.bit_generator.state)))
    return result, groups
