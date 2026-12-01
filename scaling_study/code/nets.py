"""Small learned deadlock detectors (JAX/Flax). Input: (B,10,10,4) planes = wall, goal, box, player-reachable."""
import flax.linen as nn
import jax.numpy as jnp


class CNN(nn.Module):
    ch: int
    depth: int = 5

    @nn.compact
    def __call__(self, x):
        for _ in range(self.depth):
            x = nn.relu(nn.Conv(self.ch, (3, 3), padding="SAME")(x))
        x = jnp.concatenate([x.max(axis=(1, 2)), x.mean(axis=(1, 2))], -1)
        x = nn.relu(nn.Dense(32)(x))
        return nn.Dense(1)(x)[..., 0]


class Tied(nn.Module):
    """One 3x3 conv block reused `steps` times, with the input re-injected each step."""
    ch: int
    steps: int = 8

    @nn.compact
    def __call__(self, x):
        inj = nn.Conv(self.ch, (3, 3), padding="SAME", name="inject")(x)
        h = jnp.zeros(x.shape[:3] + (self.ch,))
        block = nn.Conv(self.ch, (3, 3), padding="SAME", name="block")
        for _ in range(self.steps):
            h = nn.relu(block(h) + inj)
        x = jnp.concatenate([h.max(axis=(1, 2)), h.mean(axis=(1, 2))], -1)
        x = nn.relu(nn.Dense(32)(x))
        return nn.Dense(1)(x)[..., 0]


def make(arch):
    return {"cnn32": CNN(32), "cnn16": CNN(16), "cnn8": CNN(8), "tied32": Tied(32), "tied16": Tied(16)}[arch]
