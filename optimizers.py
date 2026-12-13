import jax
import jax.numpy as jnp
from collections.abc import Callable
from typing import NamedTuple

Params = dict[str, jax.Array]
Optimizer = tuple[Callable, Callable]

class RMSPropState(NamedTuple):
    nu: Params

def rmsprop(base_lr: float=0.001, beta: float=0.9, eps: float=1e-7) -> Optimizer:
    def init(params: Params) -> RMSPropState:
        nu = jax.tree.map(jnp.zeros_like, params)
        return RMSPropState(nu)

    def update(params: Params, gradients: Params, opt_state: RMSPropState) -> tuple[Params, RMSPropState]:
        nu = jax.tree.map(lambda v, g: beta * v + (1-beta) * g**2, opt_state.nu, gradients)
        params = jax.tree.map(lambda w, v, g: w-(base_lr / (jnp.sqrt(v)+eps))*g, params, nu, gradients)
        return (params, RMSPropState(nu))

    return (init, update)




class AdamState(NamedTuple):
    moment: Params
    nu: Params
    t: int

def adam(base_lr: float=0.001, beta_m: float=0.9, beta_nu: float=0.999, eps: float=1e-7) -> Optimizer:
    def init(params: Params) -> AdamState:
        moment = jax.tree.map(jnp.zeros_like, params)
        nu = jax.tree.map(jnp.zeros_like, params)
        return AdamState(moment, nu, 0)

    def update(params: Params, gradients: Params, opt_state: AdamState) -> tuple[Params, AdamState]:
        moment = jax.tree.map(lambda m, g: beta_m * m + (1-beta_m)*g, opt_state.moment, gradients)
        nu = jax.tree.map(lambda v, g: beta_nu * v + (1-beta_nu)* g**2, opt_state.nu, gradients)
        t = opt_state.t+1
        params = jax.tree.map(lambda w, m, v: w - (base_lr*(m/(1-beta_m**t))/(jnp.sqrt(v/(1-beta_nu**t))+eps)), params, moment, nu)
        return (params, AdamState(moment, nu, t))
    
    return (init, update)

