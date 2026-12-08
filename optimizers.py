import jax
import jax.numpy as jnp
from collections.abc import Callable

Params = dict[str, jax.Array]
Optimizer = tuple[Callable, Callable]

def rmsprop(base_lr: float=0.001, beta: float=0.9, eps: float=1e-7) -> Optimizer:
    def init(params: Params) -> Params:
        return jax.tree.map(jnp.zeros_like, params)

    def update(params: Params, gradients: Params, nu: Params) -> tuple[Params, Params]:
        nu = jax.tree.map(lambda v, g: beta * v + (1-beta) * g**2, nu, gradients)
        params = jax.tree.map(lambda w, v, g: w-(base_lr / (jnp.sqrt(v)+eps))*g, params, nu, gradients)
        return (params, nu)

    return (init, update)

def adam(base_lr: float=0.001, beta_m: float=0.9, beta_nu: float=0.999, eps: float=1e-7) -> Optimizer:
    def init(params: Params) -> tuple[Params, Params]:
        moment = jax.tree.map(jnp.zeros_like, params)
        nu = jax.tree.map(jnp.zeros_like, params)
        return (moment, nu)

    def update(params: Params, gradients: Params, moment: Params, nu: Params, t: int) -> tuple[Params, Params, Params]:
        moment = jax.tree.map(lambda m, g: beta_m * m + (1-beta_m)*g, moment, gradients)
        nu = jax.tree.map(lambda v, g: beta_nu * v + (1-beta_nu)* g**2, nu, gradients)
        params = jax.tree.map(lambda w, m, v: w - (base_lr*(m/(1-beta_m**t))/(jnp.sqrt(v/(1-beta_nu**t))+eps)), params, moment, nu)
        return (params, moment, nu)

    return (init, update)

