"""Small learned deadlock detectors (JAX/Flax). Input: (B,10,10,4) planes = wall, goal, box, player-reachable."""
import flax.linen as nn
import jax.numpy as jnp


def head(h, pool):
    """Pool the board to one vector, then a small MLP to one logit. "max" alone does not grow with box count."""
    x = h.max(axis=(1, 2)) if pool == "max" else jnp.concatenate([h.max(axis=(1, 2)), h.mean(axis=(1, 2))], -1)
    x = nn.relu(nn.Dense(32)(x))
    return nn.Dense(1)(x)[..., 0]


class CNN(nn.Module):
    ch: int
    depth: int = 5
    pool: str = "maxmean"

    @nn.compact
    def __call__(self, x):
        for _ in range(self.depth):
            x = nn.relu(nn.Conv(self.ch, (3, 3), padding="SAME")(x))
        return head(x, self.pool)


class ResCNN(nn.Module):
    """A 3x3 conv, then `blocks` residual blocks of two 3x3 convs each (receptive field 19x19)."""
    ch: int
    blocks: int = 4
    pool: str = "maxmean"

    @nn.compact
    def __call__(self, x):
        x = nn.relu(nn.Conv(self.ch, (3, 3), padding="SAME")(x))
        for _ in range(self.blocks):
            y = nn.relu(nn.Conv(self.ch, (3, 3), padding="SAME")(x))
            x = nn.relu(x + nn.Conv(self.ch, (3, 3), padding="SAME")(y))
        return head(x, self.pool)


class Tied(nn.Module):
    """One 3x3 conv block reused `steps` times, with the input re-injected each step."""
    ch: int
    steps: int = 8
    pool: str = "maxmean"

    @nn.compact
    def __call__(self, x):
        inj = nn.Conv(self.ch, (3, 3), padding="SAME", name="inject")(x)
        h = jnp.zeros(x.shape[:3] + (self.ch,))
        block = nn.Conv(self.ch, (3, 3), padding="SAME", name="block")
        for _ in range(self.steps):
            h = nn.relu(block(h) + inj)
        return head(h, self.pool)


class Gated(nn.Module):
    """A ConvGRU block reused `steps` times, with the input re-injected each step. The gates keep the state
    bounded, so it can be run for more steps than it was trained with (more thinking on bigger levels)."""
    ch: int
    steps: int = 16
    pool: str = "maxmean"

    @nn.compact
    def __call__(self, x, steps=None):
        inj = nn.Conv(self.ch, (3, 3), padding="SAME", name="inject")(x)
        gates = nn.Conv(2 * self.ch, (3, 3), padding="SAME", name="gates")
        cand = nn.Conv(self.ch, (3, 3), padding="SAME", name="cand")
        h = jnp.zeros(inj.shape)
        for _ in range(steps or self.steps):
            z, r = jnp.split(nn.sigmoid(gates(jnp.concatenate([h, inj], -1))), 2, -1)
            h = (1 - z) * h + z * jnp.tanh(cand(jnp.concatenate([r * h, inj], -1)))
        return head(h, self.pool)


def make(arch):
    return {"cnn32": CNN(32), "cnn16": CNN(16), "cnn8": CNN(8), "tied32": Tied(32), "tied16": Tied(16),
            "cnn32max": CNN(32, pool="max"), "tied32max": Tied(32, pool="max"), "cnn64": CNN(64),
            "res64": ResCNN(64), "res64x8": ResCNN(64, blocks=8), "res128": ResCNN(128), "gated32": Gated(32)}[arch]
