import numpy as np

from polarization.estimators.first_stage import FirstStage
from polarization.estimators.two_stage import fit_walk
from polarization.reporting import estimand_quantiles


def test_estimand_summaries(first_stage: FirstStage) -> None:
    """Report the Quantiles of Each Year's Joint Kernel and Scale Draws."""
    fit = fit_walk(first_stage, np.random.default_rng(1988), hyper_draws=128)
    frame = estimand_quantiles(fit, np.random.default_rng(42), 150)
    assert frame["year"].unique().sort().to_list() == first_stage.years.tolist()
    assert all(
        set(group["estimand"])
        == {
            "identifying_squared_norm",
            "squared_norm",
            "trace",
            "concentration",
            "reinforcement",
        }
        for group in frame.partition_by("year")
    )
