"""Expectation-maximisation over the steps of any model."""

from collections.abc import Callable

import torch
from torch import Tensor

from ..utils import _positive_int


def em(
    step: Callable[..., tuple[Tensor, tuple]],
    params: tuple,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> tuple[tuple[Tensor, ...], Tensor]:
    r"""Fit a model by expectation-maximisation, repeating one of its steps.

    Each call ``step(*params)`` runs an E-step and an M-step and returns the
    log-likelihood of :attr:`params`, of shape :math:`(B)`, and the new
    parameters, as :func:`kalman_em_step` does and the first two results of
    :func:`hmm_em_step` are. The iterations stop after :attr:`max_iter` steps,
    or once the log-likelihood summed over the batch rises by less than
    :attr:`tol`.

    Args:
        step (Callable): one step of expectation-maximisation.
        params (tuple of Tensors): the initial parameters.
        max_iter (int, optional): the most steps to run. Default: 100.
        tol (float, optional): the least rise of the log-likelihood to go on.
            Default: 1e-6.

    Returns:
        A tuple of two items. The first is the parameters after the last step,
        a tuple like :attr:`params`. The second is a tensor of shape
        :math:`(\text{steps})`, one entry per step run: the log-likelihood
        summed over the batch of the parameters that step started from.

    Raises:
        ValueError: if :attr:`max_iter` is not a positive integer.

    See Also:
        - :func:`~philtorch.estimation.kalman_em_step`
        - :func:`~philtorch.estimation.hmm_em_step`

    Example::

        >>> from functools import partial
        >>> from philtorch.estimation import em, kalman_em_step
        >>> # A scalar random walk, started from unit variances, fitted to four
        >>> # random signals of 50 measurements.
        >>> y = torch.randn(4, 50, 1, dtype=torch.float64)
        >>> one = torch.ones(1, 1, dtype=torch.float64)
        >>> m0 = torch.zeros(1, dtype=torch.float64)
        >>> params, history = em(
        ...     partial(kalman_em_step, y), (one, one, one, one, m0, one)
        ... )
        >>> bool(history[-1] > history[0])  # the log-likelihood rose
        True
    """
    max_iter = _positive_int(max_iter, "max_iter")
    history = []
    for _ in range(max_iter):
        log_likelihood, params = step(*params)
        history.append(log_likelihood.sum())
        if len(history) > 1 and history[-1] - history[-2] < tol:
            break
    return params, torch.stack(history)
