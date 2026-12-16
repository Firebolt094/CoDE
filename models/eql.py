"""Equation-learner (EQL) scorer: symbolic primitives that read back as a formula. Ablation."""

import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .policy import CANDIDATE_FEATURES, CONTEXT_FEATURES, Policy

UNARY = {"id": lambda z: z, "relu": torch.relu, "sq": lambda z: z * z}


def _lin_str(w, b, names, thr):
    terms = [f"{v:+.3g}*{n}" for v, n in zip(w, names) if abs(v) > thr]
    if abs(b) > thr or not terms:
        terms.append(f"{b:+.3g}")
    s = " ".join(terms)
    return s[1:] if s.startswith("+") else s


class EQL(Policy):
    """Equation learner (Martius & Lampert 2016; division output as in Sahoo et al. 2018).

    Each hidden layer: z = W x + b, then every node applies one primitive:
        unary nodes: id, relu, sq      binary nodes: mul (z_left * z_right)
    Output: linear, or safe division num/den (enables ratio rules like slack/p).
    With an L1 penalty and pruning, the network reads back as a formula (expression()).
    Context features are inputs too, so 'mul' nodes can form context x candidate
    interactions -- the EQL counterpart of the MoE gate.
    """

    def __init__(self, n_layers=1, unary=("id", "relu", "sq"), n_each=2, n_mult=2,
                 division=False, use_context=True, theta=1e-3, init_scale=0.3, seed=None, _nodes=None):
        super().__init__()
        self.use_context, self.division, self.theta = use_context, division, theta
        self.input_names = CANDIDATE_FEATURES + (CONTEXT_FEATURES if use_context else [])
        g = torch.Generator().manual_seed(seed) if seed is not None else None
        if _nodes is None:                                              # random architecture
            _nodes = [[(f, f"L{l + 1}_{f}{i}") for f in unary for i in range(n_each)] +
                      [("mul", f"L{l + 1}_mul{i}") for i in range(n_mult)] for l in range(n_layers)]
        self.nodes = _nodes                                             # per layer: [(fn, name)]
        self.layers, masks, n_in = nn.ModuleList(), [], len(self.input_names)
        for nodes in self.nodes:
            rows = sum(2 if f == "mul" else 1 for f, _ in nodes)
            lin = nn.Linear(n_in, rows)
            with torch.no_grad():
                lin.weight.copy_(torch.randn(rows, n_in, generator=g) * init_scale)
                lin.bias.zero_()
            self.layers.append(lin)
            masks.append(torch.ones(rows, n_in))
            n_in = len(nodes)
        self.out = nn.Linear(n_in, 2 if division else 1)
        with torch.no_grad():
            self.out.weight.copy_(torch.randn(self.out.weight.shape, generator=g) * init_scale)
            self.out.bias.zero_()
            if division:
                self.out.weight[1].zero_()
                self.out.bias[1] = 1.0                                  # start as num / 1
        for i, m in enumerate(masks + [torch.ones_like(self.out.weight)]):
            self.register_buffer(f"mask{i}", m)

    def _masks(self):
        return [getattr(self, f"mask{i}") for i in range(len(self.layers) + 1)]

    def _layer(self, x, i):
        z = Fn.linear(x, self.layers[i].weight * self._masks()[i], self.layers[i].bias)
        cols, r = [], 0
        for f, _ in self.nodes[i]:
            if f == "mul":
                cols.append(z[..., r] * z[..., r + 1]); r += 2
            else:
                cols.append(UNARY[f](z[..., r])); r += 1
        return torch.stack(cols, -1)

    def _forward_out(self, ctx):
        x, c = self.inputs(ctx)
        if self.use_context:
            x = torch.cat([x, c[:, None, :].expand(-1, x.shape[1], -1)], -1)
        for i in range(len(self.layers)):
            x = self._layer(x, i)
        return Fn.linear(x, self.out.weight * self._masks()[-1], self.out.bias)

    def forward(self, ctx):
        o = self._forward_out(ctx)
        if not self.division:
            return o[..., 0]
        num, den = o[..., 0], o[..., 1]
        return torch.where(den > self.theta, num / den.clamp(min=self.theta), torch.zeros_like(num))

    def regularizer(self, ctx=None):
        """L1 on all active weights (+ penalty keeping denominators above theta if ctx given)."""
        l1 = sum((l.weight * m).abs().sum() for l, m in zip(self.layers, self._masks())) + \
             (self.out.weight * self._masks()[-1]).abs().sum()
        if self.division and ctx is not None:
            den = self._forward_out(ctx)[..., 1]
            l1 = l1 + torch.relu(self.theta - den)[ctx["conflict"]].mean()
        return l1

    @torch.no_grad()
    def prune(self, threshold=1e-2):
        """Freeze weights below threshold at zero (standard EQL: L1 phase -> prune -> fine-tune)."""
        for l, m in zip(list(self.layers) + [self.out], self._masks()):
            m.mul_((l.weight.abs() >= threshold).float())
            l.weight.mul_(m)

    def n_params(self):
        return int(sum(m.sum() for m in self._masks())) + sum(l.bias.numel() for l in self.layers) + self.out.bias.numel()

    @torch.no_grad()
    def expression(self, threshold=1e-3):
        """Read the network back as a formula over the input feature names."""
        exprs = list(self.input_names)
        for i, nodes in enumerate(self.nodes):
            W = (self.layers[i].weight * self._masks()[i]).tolist()
            b = self.layers[i].bias.tolist()
            new, r = [], 0
            for f, _ in nodes:
                if f == "mul":
                    new.append(f"({_lin_str(W[r], b[r], exprs, threshold)})*({_lin_str(W[r + 1], b[r + 1], exprs, threshold)})")
                    r += 2
                else:
                    s = _lin_str(W[r], b[r], exprs, threshold)
                    new.append({"id": f"({s})", "relu": f"relu({s})", "sq": f"({s})**2"}[f])
                    r += 1
            exprs = new
        Wo, bo = (self.out.weight * self._masks()[-1]).tolist(), self.out.bias.tolist()
        num = _lin_str(Wo[0], bo[0], exprs, threshold)
        return f"safe_div({num}, {_lin_str(Wo[1], bo[1], exprs, threshold)})" if self.division else num

    # -- spec round trip (named rows, same style as the MoE) ---------------------------
    @torch.no_grad()
    def to_spec(self, digits=4):
        r = lambda v: round(v, digits)
        named = lambda row, names: {n: r(v) for n, v in zip(names, row) if abs(v) > 1e-8}
        names, layers = list(self.input_names), []
        for i, nodes in enumerate(self.nodes):
            W = (self.layers[i].weight * self._masks()[i]).tolist()
            b = self.layers[i].bias.tolist()
            out, row = [], 0
            for f, n in nodes:
                if f == "mul":
                    out.append({"name": n, "fn": "mul", "left": {"w": named(W[row], names), "b": r(b[row])},
                                "right": {"w": named(W[row + 1], names), "b": r(b[row + 1])}})
                    row += 2
                else:
                    out.append({"name": n, "fn": f, "w": named(W[row], names), "b": r(b[row])})
                    row += 1
            layers.append({"nodes": out})
            names = [n for _, n in nodes]
        Wo, bo = (self.out.weight * self._masks()[-1]).tolist(), self.out.bias.tolist()
        output = ({"num": {"w": named(Wo[0], names), "b": r(bo[0])}, "den": {"w": named(Wo[1], names), "b": r(bo[1])}}
                  if self.division else {"w": named(Wo[0], names), "b": r(bo[0])})
        return {"type": "eql", "use_context": self.use_context, "division": self.division,
                "theta": self.theta, "layers": layers, "output": output}

    @classmethod
    def from_spec(cls, spec):
        nodes = [[(n["fn"], n["name"]) for n in L["nodes"]] for L in spec["layers"]]
        net = cls(use_context=spec["use_context"], division=spec["division"],
                  theta=spec.get("theta", 1e-3), _nodes=nodes)
        names = list(net.input_names)

        def fill(row_w, row_b, wb, names):
            row_w.zero_()
            for k, v in wb.get("w", {}).items():
                row_w[names.index(k)] = v
            row_b.fill_(wb.get("b", 0.0))

        with torch.no_grad():
            for i, L in enumerate(spec["layers"]):
                lw, lb, row = net.layers[i].weight, net.layers[i].bias, 0
                for n in L["nodes"]:
                    if n["fn"] == "mul":
                        fill(lw[row], lb[row], n["left"], names)
                        fill(lw[row + 1], lb[row + 1], n["right"], names)
                        row += 2
                    else:
                        fill(lw[row], lb[row], n, names)
                        row += 1
                names = [n["name"] for n in L["nodes"]]
            o = spec["output"]
            if spec["division"]:
                fill(net.out.weight[0], net.out.bias[0:1], o["num"], names)
                fill(net.out.weight[1], net.out.bias[1:2], o["den"], names)
            else:
                fill(net.out.weight[0], net.out.bias[0:1], o, names)
        return net
