from itertools import chain

import pytest
import torch
import torch._dynamo.testing

from philtorch.lpv import state_space
from philtorch.lpv import state_space_recursion as lpv_state_space
from philtorch.mat import companion

from ._cases import each_choice, time_varying_coeffs


# Each block multiplies unroll_factor - 1 matrices with matrices_cumdot, so
# 5, 9 and 13 cover products over 4 = 2 * 2, 8 = 2 * 2 * 2 and 12 = 2 * 2 * 3
# matrices, which it used to multiply in the wrong order.
@pytest.mark.parametrize("unroll_factor", [2, 3, 5, 9, 13])
def test_ssm_unrolling(unroll_factor):
    """Test that unrolling works correctly in LPV state_space."""
    batch_size = 2
    N = 17
    order = 2

    _, a = time_varying_coeffs(batch_size, N, order, order)
    x = torch.randn(batch_size, N).double()
    A = companion(a).double()
    zi = torch.randn(batch_size, order).double()

    output_naive = lpv_state_space(A, zi, x)  # The default kernels
    output_unrolled = lpv_state_space(
        A, zi, x, unroll_factor=unroll_factor
    )  # Unrolled implementation
    # Check output shape
    assert torch.allclose(output_naive, output_unrolled), torch.max(
        torch.abs(output_naive - output_unrolled)
    )


def test_ssm_unrolling_in_half_precision_rounds_a_block_product_once():
    # With no input, the state after a block is the product of its matrices applied
    # to zi: float16 matrices multiply in float32 and round once.
    torch.manual_seed(0)
    block_size, batch_size = 3, 512
    A = (torch.rand(batch_size, block_size + 1, 1, 1) * 0.5 + 0.7).half()
    x = torch.zeros(batch_size, block_size + 1).half()
    zi = torch.ones(batch_size, 1).half()
    y, _ = state_space(A, x, zi=zi, unroll_factor=block_size)
    expected = A.float()[:, :block_size].prod(1).half()
    torch.testing.assert_close(y[:, block_size, 0], expected[:, 0, 0], rtol=0, atol=0)


@pytest.mark.parametrize(
    ("x_B_shape", "A_shape", "C_shape", "zi_shape"),
    each_choice(
        [
            ((5, 97), (3,)),
            ((5, 97), (5, 3)),
            ((5, 97), (5, 97, 3)),
            ((5, 97), (97, 3)),
            ((5, 97, 3), None),
            ((5, 97, 2), (3, 2)),
            ((5, 97, 2), (5, 3, 2)),
            ((5, 97, 2), (97, 3, 2)),
            ((5, 97, 2), (5, 97, 3, 2)),
        ],
        [(97, 3, 3), (5, 97, 3, 3)],
        [None, (3,), (5, 3), (2, 3), (5, 2, 3), (97, 3), (5, 97, 3), (97, 2, 3), (5, 97, 2, 3)],
        [None, (3,), (5, 3)],
    ),
)
def test_ssm_shape_handling(x_B_shape, A_shape, C_shape, zi_shape):
    unroll_factor = 3
    (x_shape, B_shape), D_shape = x_B_shape, None

    x = torch.randn(*x_shape)
    A = torch.randn(*A_shape)
    B = torch.randn(*B_shape) if B_shape is not None else None
    C = torch.randn(*C_shape) if C_shape is not None else None
    if D_shape is None:
        D = None
    else:
        D = torch.randn(D_shape)
    zi = torch.randn(*zi_shape) if zi_shape is not None else None

    result = state_space(A=A, x=x, B=B, C=C, D=D, zi=zi, unroll_factor=unroll_factor)

    if zi is not None:
        y, zf = result
        assert zf.shape[-1] == zi_shape[-1]
    else:
        y = result

    assert y.shape[:2] == x.shape[:2]

    if y.dim() == 3:
        if C_shape is None:
            assert y.shape[2] == A.shape[-1]
        elif len(C_shape) == 2:
            assert y.shape[2] == C_shape[0]
        elif len(C_shape) == 3:
            assert y.shape[2] == C_shape[1]
        elif len(C_shape) == 4:
            assert y.shape[2] == C_shape[2]
        else:
            assert False, f"Unexpected C_shape: {C_shape}"


# Each group fixes x's dimensions and the D, B and C shapes that go with them.
_A_SHAPES = [(97, 3, 3), (5, 97, 3, 3)]
_ZI_SHAPES = [None, (3,), (5, 3)]


@pytest.mark.parametrize(
    ("D_shape", "x_shape", "B_shape", "C_shape", "A_shape", "zi_shape"),
    list(
        chain(
            each_choice(
                [(5,), (1,), (), (97,), (5, 97)],
                [(5, 97)],
                [(3,), (97, 3), (5, 3), (5, 97, 3)],
                [(3,), (97, 3), (5, 3), (5, 97, 3)],
                _A_SHAPES,
                _ZI_SHAPES,
            ),
            each_choice(
                [(1,), (), (2, 2), (5, 2, 2), (97, 2, 2), (5, 97, 2, 2)],
                [(5, 97, 2)],
                [(3, 2), (97, 3, 2), (5, 3, 2), (5, 97, 3, 2)],
                [(2, 3), (97, 2, 3), (5, 2, 3), (5, 97, 2, 3)],
                _A_SHAPES,
                _ZI_SHAPES,
            ),
            each_choice(
                [(4,), (5, 4), (5, 97, 4), (97, 4)],
                [(5, 97)],
                [(3,), (97, 3), (5, 3), (5, 97, 3)],
                [(4, 3), (97, 4, 3), (5, 4, 3), (5, 97, 4, 3)],
                _A_SHAPES,
                _ZI_SHAPES,
            ),
            each_choice(
                [(7, 2), (5, 7, 2), (5, 97, 7, 2)],
                [(5, 97, 2)],
                [(3, 2), (97, 3, 2), (5, 3, 2), (5, 97, 3, 2)],
                [(7, 3), (97, 7, 3), (5, 7, 3), (5, 97, 7, 3)],
                _A_SHAPES,
                _ZI_SHAPES,
            ),
            each_choice(
                [(2,), (5, 2), (97, 2), (5, 97, 2)],
                [(5, 97, 2)],
                [(3, 2), (97, 3, 2), (5, 3, 2), (5, 97, 3, 2)],
                [(3,), (97, 3), (5, 3), (5, 97, 3)],
                _A_SHAPES,
                _ZI_SHAPES,
            ),
        )
    ),
)
def test_ssm_D_shape_handling(x_shape, A_shape, B_shape, C_shape, D_shape, zi_shape):
    unroll_factor = 4

    x = torch.randn(*x_shape)
    A = torch.randn(*A_shape)
    B = torch.randn(*B_shape)
    C = torch.randn(*C_shape)
    D = torch.randn(D_shape)
    zi = torch.randn(*zi_shape) if zi_shape is not None else None

    result = state_space(A=A, x=x, B=B, C=C, D=D, zi=zi, unroll_factor=unroll_factor)

    if zi is not None:
        y, zf = result
        assert zf.shape[-1] == zi_shape[-1]
    else:
        y = result

    assert y.shape[:2] == x.shape[:2]


def test_state_space_compiles_once_for_every_length():
    # Its shape checks must not specialize on the sizes, as formatting them would.
    counter = torch._dynamo.testing.CompileCounter()
    compiled = torch.compile(state_space, backend=counter, fullgraph=True, dynamic=True)
    for N in (5, 7):
        compiled(torch.rand(N, 2, 2) * 0.5, torch.randn(3, N), C=torch.ones(2))
    assert counter.frame_count == 1


def test_state_space_scalar_D_of_one_with_a_single_signal():
    # D of shape (1,) is a shared scalar for a 3-D x, as () is: it used to be
    # read as one value per signal, which a batch of 1 matches.
    A = torch.rand(1, 8, 2, 2) * 0.1
    x = torch.randn(1, 8, 3)
    B = torch.randn(2, 3)
    C = torch.randn(3, 2)
    expected = state_space(A, x, B=B, C=C, D=torch.tensor(0.5))
    result = state_space(A, x, B=B, C=C, D=torch.tensor([0.5]))
    torch.testing.assert_close(result, expected)


def test_state_space_D_of_one_output():
    # With a (1, M) C, a (1,) D is the gain of that one output, not a scalar.
    A = torch.rand(8, 2, 2) * 0.1
    x = torch.randn(3, 8)
    C, D = torch.randn(1, 2), torch.randn(1)
    expected = state_space(A, x, C=C) + x[..., None] * D
    torch.testing.assert_close(state_space(A, x, C=C, D=D), expected)


def test_state_space_per_signal_B_when_time_states_and_features_agree():
    # With N = M = F, B of shape (batch, M, F) is one input matrix per signal,
    # for a 3-D x: it used to be read as (batch, N, M), a 2-D x's layout.
    A = torch.rand(2, 3, 3, 3) * 0.1
    x = torch.randn(2, 3, 3)
    B = torch.randn(2, 3, 3)
    expected = torch.cat([state_space(A[i : i + 1], x[i : i + 1], B=B[i]) for i in range(2)])
    torch.testing.assert_close(state_space(A, x, B=B), expected)


def test_state_space_per_signal_D_of_one_output_with_as_many_signals_as_steps():
    A = torch.rand(4, 2, 2) * 0.1
    x, D = torch.randn(4, 4), torch.randn(4, 4)
    C = torch.randn(2)
    expected = torch.cat([state_space(A, x[i : i + 1], C=C, D=D[i]) for i in range(4)])
    torch.testing.assert_close(state_space(A, x, C=C, D=D), expected)
