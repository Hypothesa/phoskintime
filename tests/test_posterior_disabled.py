"""N6: posterior sampling is refused under the legacy data term (not a likelihood); LK-2 allows it with
observation_model = log_fc_gaussian."""
from types import SimpleNamespace

import pytest


def test_default_is_off_and_passes():
    from phoskintime.networkmodel.run.runner import check_posterior_disabled

    check_posterior_disabled(SimpleNamespace(posterior_method="none"))


def test_request_is_refused_with_n6_message():
    from phoskintime.networkmodel.run.runner import check_posterior_disabled

    with pytest.raises(ValueError, match="N6"):
        check_posterior_disabled(SimpleNamespace(posterior_method="laplace"))


def test_allowed_with_the_lk1_likelihood():
    from phoskintime.networkmodel.run.runner import check_posterior_disabled

    check_posterior_disabled(SimpleNamespace(posterior_method="laplace", observation_model="log_fc_gaussian"))


def test_mcmc_is_refused_under_the_legacy_data_term_too():
    from phoskintime.networkmodel.run.runner import check_posterior_disabled

    with pytest.raises(ValueError, match="N6"):
        check_posterior_disabled(SimpleNamespace(posterior_method="mcmc", observation_model="linear_fc_mse"))
