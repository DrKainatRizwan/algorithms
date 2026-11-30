"""Reverse-mode automatic differentiation engine with gradient checking."""
from .tensor import Tensor, unbroadcast
from .functional import (softmax, log_softmax, logsumexp, cross_entropy, mse_loss,
                         binary_cross_entropy_with_logits, gelu)
from .forward import Dual, jvp, gradient_forward, dexp, dlog, dtanh, dsin
from .gradcheck import (numerical_gradient, gradcheck, grad, hessian,
                        hessian_vector_product, jacobian, relative_error)
from .nn import Linear, Sequential, Activation, mlp, SGD, Adam

__all__ = [n for n in dir() if not n.startswith("_")]
