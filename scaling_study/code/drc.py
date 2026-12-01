"""Re-implementation of FAR AI's DRC(3,3) Sokoban network forward pass (JAX), loading their Flax checkpoint.

Follows cleanba/convlstm.py: two 4x4 SAME embed convs (no activation), 3 ConvLSTM cells x 3 repeats per tick,
pool-and-inject (per-channel projection of max/mean of the cell's previous h), fence (boundary) term,
gate order i,j,f,o with tanh candidate / sigmoid input & forget / tanh output gate, skip_final adds the
embedding to the top h, then flatten -> Dense(256)+ReLU -> actor (4 logits) / critic (1 value).
Observation: 10x10 RGB uint8 (gym-sokoban tiny-world colors), scaled by 1/255.
"""
import numpy as np
import jax
import jax.numpy as jnp
from flax import serialization

COLORS = {"wall": (0, 0, 0), "floor": (243, 248, 238), "target": (254, 126, 125),
          "box_on_target": (254, 95, 56), "box": (142, 121, 56), "player": (160, 212, 56),
          "player_on_target": (219, 212, 56)}


def load_params(path):
    st = serialization.msgpack_restore(open(path, "rb").read())
    tree = st["params"]
    if "params" in tree:
        tree = tree["params"]
    p = jax.tree_util.tree_map(lambda a: jnp.asarray(a[0]), tree)  # un-replicate
    return p


def render(walls, goals, boxes, player):
    """walls/goals/boxes: bool (10,10); player: (r,c). Returns (10,10,3) uint8."""
    obs = np.zeros((10, 10, 3), np.uint8)
    obs[:] = COLORS["floor"]
    obs[goals] = COLORS["target"]
    obs[boxes & ~goals] = COLORS["box"]
    obs[boxes & goals] = COLORS["box_on_target"]
    obs[walls] = COLORS["wall"]
    r, c = player
    obs[r, c] = COLORS["player_on_target"] if goals[r, c] else COLORS["player"]
    return obs


def _conv(x, k, b=None, padding="SAME"):
    y = jax.lax.conv_general_dilated(x, k, (1, 1), padding, dimension_numbers=("NHWC", "HWIO", "NHWC"))
    return y if b is None else y + b


class DRC:
    def __init__(self, params, n_layers=3, repeats=3):
        self.p = params
        self.n, self.r = n_layers, repeats
        net = params["network_params"]
        ring = jnp.pad(jnp.zeros((1, 10, 10, 1)), ((0, 0), (1, 1), (1, 1), (0, 0)), constant_values=1.0)
        self.fence = [_conv(ring, net[f"cell_list_{d}"]["fence"]["kernel"], padding="VALID") for d in range(n_layers)]
        self._step = jax.jit(self._step_impl)

    def init_carry(self, batch):
        z = jnp.zeros((batch, 10, 10, 32))
        return tuple((z, z) for _ in range(self.n))

    def _cell(self, d, x, prev_h, c, h):
        cp = self.p["network_params"][f"cell_list_{d}"]
        proj = cp["project"]
        pooled = proj[0] * h.max(axis=(1, 2)) + proj[1] * h.mean(axis=(1, 2))
        pooled = jnp.broadcast_to(pooled[:, None, None, :], h.shape)
        inp = jnp.concatenate([x, prev_h, pooled], axis=-1)
        gates = _conv(inp, cp["ih"]["kernel"], cp["ih"]["bias"]) + _conv(h, cp["hh"]["kernel"]) + self.fence[d]
        i, j, f, o = jnp.split(gates, 4, axis=-1)
        new_c = c * jax.nn.sigmoid(f) + jnp.tanh(i) * jax.nn.sigmoid(j)
        new_h = jnp.tanh(new_c) * jnp.tanh(o)
        return new_c, new_h

    def _step_impl(self, carry, obs_u8):
        net = self.p["network_params"]
        x = obs_u8.astype(jnp.float32) / 255.0
        x = _conv(x, net["conv_list_0"]["kernel"], net["conv_list_0"]["bias"])
        x = _conv(x, net["conv_list_1"]["kernel"], net["conv_list_1"]["bias"])
        carry = list(carry)
        for _ in range(self.r):
            prev = carry[-1][1]
            for d in range(self.n):
                c, h = carry[d]
                nc, nh = self._cell(d, x, prev, c, h)
                carry[d] = (nc, nh)
                prev = nh
        out = carry[-1][1] + x  # skip_final
        flat = out.reshape(out.shape[0], -1)
        hid = jax.nn.relu(flat @ net["dense_list_0"]["kernel"] + net["dense_list_0"]["bias"])
        logits = hid @ self.p["actor_params"]["Output"]["kernel"] + self.p["actor_params"]["Output"]["bias"]
        value = (hid @ self.p["critic_params"]["Output"]["kernel"] + self.p["critic_params"]["Output"]["bias"])[:, 0]
        pooled = jnp.concatenate([jnp.concatenate([h.max(axis=(1, 2)), h.mean(axis=(1, 2))], -1)
                                  for (_, h) in carry], -1)
        return tuple(carry), logits, value, hid, pooled

    def step(self, carry, obs_u8):
        return self._step(carry, jnp.asarray(obs_u8))
