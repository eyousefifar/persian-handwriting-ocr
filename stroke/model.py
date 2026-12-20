"""A small conditional autoregressive model of pen strokes (about 5.3M parameters).

The text (characters in writing order, ending in `<eos>`) goes through an embedding and a two-layer BiGRU, so
every character gets a context vector that knows its neighbours: that is what gives Persian letters their
joined and free forms.  The decoder is a two-layer GRU over the stroke points, teacher-forced with the previous
point (dx, dy, pen, pressure, end) during training.  It runs on a clock: the step count over the points a text
of that length is expected to take, fed to the GRU and the guide of its attention.  At every point the decoder
attends to the characters near the one the clock says it is writing (a Gaussian prior of learnable width around
the expected character, refined by a content term).  The pen therefore never goes back to a finished character
and the attention cannot collapse, which it does with free monotonic attention on words this short.  A writer
embedding conditions the decoder's initial state and its input.

The output head predicts the next point: a mixture of bivariate Gaussians for (dx, dy), Bernoulli pen (up or
down) and end, and a Gaussian for pressure.  `loss` is the mean negative log-likelihood per point; `sample`
draws points one at a time until `end`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

POINT = 5  # dx, dy, pen, pressure, end
SIGMA_MIN, SIGMA_MAX = 0.01, 50.0  # units: one pen-down step is one unit, a pen-up jump is a few tens
PRESSURE_SIGMA_MIN = 0.01
RHO_MAX = 0.95


@dataclass
class Config:
    vocab_size: int
    writers: int
    points_per_char: float  # points a character takes on average: the scale of the decoder's clock
    char_dim: int = 128
    enc_hidden: int = 256  # per direction
    enc_layers: int = 2
    point_dim: int = 64
    dec_hidden: int = 512
    dec_layers: int = 2
    writer_dim: int = 32
    attention: int = 256
    mixtures: int = 20
    dropout: float = 0.1

    def dict(self) -> dict:
        return asdict(self)


class StrokeModel(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        context = 2 * cfg.enc_hidden
        self.char = nn.Embedding(cfg.vocab_size, cfg.char_dim)
        self.encoder = nn.GRU(cfg.char_dim, cfg.enc_hidden, cfg.enc_layers, batch_first=True, bidirectional=True,
                              dropout=cfg.dropout if cfg.enc_layers > 1 else 0.0)
        self.enc_norm = nn.LayerNorm(context)
        self.writer = nn.Embedding(cfg.writers, cfg.writer_dim)
        self.start = nn.Linear(cfg.writer_dim, cfg.dec_layers * cfg.dec_hidden)
        self.point_in = nn.Sequential(nn.Linear(POINT, cfg.point_dim), nn.GELU())
        nn.init.normal_(self.point_in[0].weight, std=0.05)  # a pen-up jump is tens of units
        self.sos = nn.Parameter(torch.zeros(POINT))  # the input before the first point
        self.decoder = nn.GRU(cfg.point_dim + cfg.writer_dim + 1, cfg.dec_hidden, cfg.dec_layers, batch_first=True,
                              dropout=cfg.dropout if cfg.dec_layers > 1 else 0.0)
        self.log_width = nn.Parameter(torch.tensor(math.log(1.5)))  # the prior's width in characters
        self.query = nn.Linear(cfg.dec_hidden, cfg.attention)
        self.key = nn.Linear(context, cfg.attention)
        self.head = nn.Sequential(nn.Linear(cfg.dec_hidden + context, cfg.dec_hidden), nn.Tanh(),
                                  nn.Linear(cfg.dec_hidden, 6 * cfg.mixtures + 4))

    # ---- pieces shared by training and sampling

    def encode(self, text: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """text (B, L) -> a context vector per character (B, L, 2 * enc_hidden) and the mask of real characters."""
        context, _ = self.encoder(self.char(text))
        mask = torch.arange(text.shape[1], device=text.device) < lengths[:, None]
        return self.enc_norm(context), mask

    def initial_state(self, writer: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Writer ids (B,) -> the GRU's initial state (layers, B, dec_hidden) and the embedding (B, writer_dim)."""
        embedding = self.writer(writer)
        state = self.start(embedding).view(-1, self.cfg.dec_layers, self.cfg.dec_hidden).transpose(0, 1)
        return state.contiguous(), embedding

    def clock(self, lengths: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
        """The clock (B, T): `steps` (B, T) points drawn so far over the points a text of `lengths` (B,) takes."""
        return steps / (lengths[:, None] * self.cfg.points_per_char)

    def attend(self, h: torch.Tensor, context: torch.Tensor, mask: torch.Tensor, steps: torch.Tensor):
        """h (B, T, dec_hidden) -> the attention context (B, T, C).

        Every point looks at the character the clock says is being written (`steps / points_per_char`), with a
        Gaussian prior of learnable width, refined by a content term.  In float32: the prior is in exponents."""
        with torch.autocast(h.device.type, enabled=False):
            h, context = h.float(), context.float()
            scores = self.query(h) @ self.key(context).transpose(1, 2) / math.sqrt(self.cfg.attention)
            distance = torch.arange(context.shape[1], device=h.device)[None, None, :] - (steps / self.cfg.points_per_char)[:, :, None]
            scores = scores - 0.5 * (distance / self.log_width.exp()) ** 2
            weights = scores.masked_fill(~mask[:, None, :], float("-inf")).softmax(-1)
            return weights @ context

    def forward(self, text, lengths, writer, points):
        """Teacher-forced outputs (B, T, 6 * mixtures + 4), one per point of `points` (B, T, 5)."""
        context, mask = self.encode(text, lengths)
        state, embedding = self.initial_state(writer)
        inputs = torch.cat([self.sos.expand(points.shape[0], 1, POINT), points[:, :-1]], dim=1)
        steps = torch.arange(points.shape[1], device=points.device, dtype=torch.float32).expand(points.shape[0], -1)
        x = torch.cat([self.point_in(inputs), embedding[:, None, :].expand(-1, points.shape[1], -1),
                       self.clock(lengths, steps)[..., None]], dim=-1)
        h, _ = self.decoder(x, state)
        return self.head(torch.cat([h.float(), self.attend(h, context, mask, steps)], dim=-1))

    @torch.no_grad()
    def sample(self, text, lengths, writer, temperature: float = 1.0, max_points: int = 1500,
               generator: torch.Generator | None = None) -> list[torch.Tensor]:
        """Draw a stroke sequence (T, 5) for each text, one point at a time, until `end` or `max_points`."""
        context, mask = self.encode(text, lengths)
        state, embedding = self.initial_state(writer)
        previous = self.sos.expand(text.shape[0], 1, POINT)
        done = torch.zeros(text.shape[0], dtype=torch.bool, device=text.device)
        points: list[list[torch.Tensor]] = [[] for _ in range(text.shape[0])]
        for step in range(max_points):
            steps = torch.full((text.shape[0], 1), float(step), device=text.device)
            x = torch.cat([self.point_in(previous), embedding[:, None, :], self.clock(lengths, steps)[..., None]], dim=-1)
            h, state = self.decoder(x, state)
            attended = self.attend(h, context, mask, steps)
            out = self.head(torch.cat([h.float(), attended], dim=-1))
            # after a pen-up waypoint the pen always comes down, as in every line of the data
            drawn = self.draw(out[:, 0], temperature, generator, must_draw=(previous[:, 0, 2] < 0.5) & (step > 0))
            for b, point in enumerate(drawn):
                if not done[b]:
                    points[b].append(point)
            done |= drawn[:, 4] > 0.5
            if done.all():
                break
            previous = drawn[:, None, :]
        return [torch.stack(p) if p else text.new_zeros(0, POINT) for p in points]

    def draw(self, out: torch.Tensor, temperature: float, generator: torch.Generator | None, must_draw: torch.Tensor) -> torch.Tensor:
        """One sample (B, 5) of the distributions `out` (B, 6 * mixtures + 4) names; the pen is down wherever
        `must_draw` (B,) holds."""
        weights, mu_x, mu_y, sigma_x, sigma_y, rho, pen, end, pressure_mu, pressure_sigma = parameters(
            out.float(), self.cfg.mixtures, temperature)
        which = torch.multinomial(weights, 1, generator=generator).squeeze(1)
        pick = torch.arange(out.shape[0], device=out.device)
        a, b, c = torch.randn(3, out.shape[0], generator=generator, device=out.device)
        dx = mu_x[pick, which] + sigma_x[pick, which] * a
        dy = mu_y[pick, which] + sigma_y[pick, which] * (rho[pick, which] * a + (1 - rho[pick, which] ** 2).sqrt() * b)
        pen = torch.where(must_draw, torch.ones_like(pen), torch.bernoulli(pen, generator=generator))
        end = torch.bernoulli(end, generator=generator)
        pressure = (pressure_mu + pressure_sigma * c).clamp(0.0, 1.0)
        return torch.stack([dx, dy, pen, pressure * pen, end], dim=-1)


def parameters(out: torch.Tensor, mixtures: int, temperature: float = 1.0):
    """The distributions an output tensor (..., 6 * mixtures + 4) names: mixture weights, means, widths and
    correlations (..., mixtures) for (dx, dy); the pen and end probabilities and the pressure mean and width
    (...).  `temperature` below one sharpens the weights and the Bernoullis and shrinks the widths."""
    weights = (out[..., :mixtures] / temperature).softmax(-1)
    mu_x, mu_y, log_sx, log_sy, rho = out[..., mixtures:6 * mixtures].chunk(5, dim=-1)
    sigma_x = log_sx.clamp(math.log(SIGMA_MIN), math.log(SIGMA_MAX)).exp() * temperature
    sigma_y = log_sy.clamp(math.log(SIGMA_MIN), math.log(SIGMA_MAX)).exp() * temperature
    pen, end, pressure_mu, pressure_log_sigma = out[..., 6 * mixtures:].unbind(-1)
    return (weights, mu_x, mu_y, sigma_x, sigma_y, rho.tanh() * RHO_MAX,
            (pen / temperature).sigmoid(), (end / temperature).sigmoid(), pressure_mu,
            pressure_log_sigma.clamp(math.log(PRESSURE_SIGMA_MIN), 0.0).exp() * temperature)


def loss(outputs: torch.Tensor, points: torch.Tensor, lengths: torch.Tensor, mixtures: int) -> torch.Tensor:
    """Mean negative log-likelihood per real point: (dx, dy) under the mixture, pen and end under the Bernoullis,
    pressure under its Gaussian.  outputs (B, T, 6 * mixtures + 4), points (B, T, 5), lengths (B,)."""
    x, y, pen, pressure, end = points.float().unbind(-1)
    _, mu_x, mu_y, sigma_x, sigma_y, rho, pen_p, end_p, pressure_mu, pressure_sigma = parameters(outputs.float(), mixtures)
    zx, zy = (x[..., None] - mu_x) / sigma_x, (y[..., None] - mu_y) / sigma_y
    one_minus = 1 - rho * rho
    nll = 0.5 * one_minus.log() + (sigma_x * sigma_y).log() + (zx * zx - 2 * rho * zx * zy + zy * zy) / (2 * one_minus)
    mixture_nll = -torch.logsumexp(outputs[..., :mixtures].float().log_softmax(-1) - nll - math.log(2 * math.pi), dim=-1)
    pressure_nll = 0.5 * ((pressure - pressure_mu) / pressure_sigma) ** 2 + pressure_sigma.log()
    per_point = mixture_nll + pressure_nll + F.binary_cross_entropy(pen_p, pen, reduction="none") \
        + F.binary_cross_entropy(end_p, end, reduction="none") + 1.5 * math.log(2 * math.pi)
    real = torch.arange(points.shape[1], device=points.device) < lengths[:, None]
    return per_point[real].mean()
