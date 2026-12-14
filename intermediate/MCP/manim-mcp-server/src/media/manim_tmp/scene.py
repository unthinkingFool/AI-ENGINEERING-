from manim import *
import numpy as np

def T(s, size=26, color=WHITE):
    return Text(s, font_size=size, color=color)

def M(arr, s=1.0):
    """LaTeX-free matrix: Text numbers + hand-drawn brackets."""
    arr = np.array(arr, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    r, c = arr.shape
    cells = VGroup(*[VGroup(*[Text(f"{arr[i, j]:.2f}", font_size=22) for j in range(c)]).arrange(RIGHT, buff=0.35)
                     for i in range(r)]).arrange(DOWN, buff=0.28)
    # align columns
    for j in range(c):
        xs = max(cells[i][j].width for i in range(r))
    h, w = cells.height + 0.3, cells.width + 0.3
    l = VMobject(color=WHITE).set_points_as_corners([
        cells.get_left() + [-0.1, h/2, 0] + [0.15, 0, 0], cells.get_left() + [-0.1, h/2, 0],
        cells.get_left() + [-0.1, -h/2, 0], cells.get_left() + [-0.1, -h/2, 0] + [0.15, 0, 0]])
    rr = VMobject(color=WHITE).set_points_as_corners([
        cells.get_right() + [0.1, h/2, 0] + [-0.15, 0, 0], cells.get_right() + [0.1, h/2, 0],
        cells.get_right() + [0.1, -h/2, 0], cells.get_right() + [0.1, -h/2, 0] + [-0.15, 0, 0]])
    return VGroup(l, cells, rr).scale(s)

class ForwardProp(Scene):
    def construct(self):
        rng = np.random.default_rng(7)
        x  = np.array([1.0, 0.5, -1.0])
        W1 = np.round(rng.uniform(-1, 1, (4, 3)), 1); b1 = np.round(rng.uniform(-0.5, 0.5, 4), 1)
        W2 = np.round(rng.uniform(-1, 1, (3, 4)), 1); b2 = np.round(rng.uniform(-0.5, 0.5, 3), 1)
        W3 = np.round(rng.uniform(-1, 1, (3, 3)), 1); b3 = np.round(rng.uniform(-0.5, 0.5, 3), 1)

        z1 = W1 @ x + b1;  a1 = np.tanh(z1)
        mu = a1.mean();    var = a1.var();  n = (a1 - mu) / np.sqrt(var + 1e-5)
        z2 = W2 @ n + b2;  a2 = np.tanh(z2)
        o  = W3 @ a2 + b3
        e  = np.exp(o - o.max()); p = e / e.sum()

        def line(*parts, w=12.3):
            g = VGroup(*parts).arrange(RIGHT, buff=0.2)
            if g.width > w:
                g.scale_to_fit_width(w)
            return g

        title = T("Neural Network Forward Propagation", 40)
        self.play(Write(title)); self.wait(0.5)
        self.play(title.animate.scale(0.5).to_edge(UP))

        # ----- diagram -----
        sizes  = [3, 4, 4, 3, 3, 3, 3]
        labels = ["Input\nx", "Dense\n4 perceptrons", "LayerNorm", "Dense\n3 perceptrons",
                  "Output\nlayer", "Softmax", "Output\nprobs"]
        xs = np.linspace(-5.4, 5.4, len(sizes))
        layers = VGroup()
        for xi, sz in zip(xs, sizes):
            col = VGroup(*[Circle(radius=0.22, color=BLUE, fill_opacity=0.2) for _ in range(sz)]).arrange(DOWN, buff=0.35)
            col.move_to([xi, 0.1, 0]); layers.add(col)
        edges = VGroup()
        for i in range(len(sizes) - 1):
            dense = i in (0, 2, 3)
            for ai, a in enumerate(layers[i]):
                for bi, b in enumerate(layers[i + 1]):
                    if dense or ai == bi:
                        edges.add(Line(a.get_center(), b.get_center(), stroke_width=1.2, stroke_opacity=0.5, color=GREY_B))
        names = VGroup(*[Text(l, font_size=15).next_to(layers[i], DOWN, buff=0.35) for i, l in enumerate(labels)]).shift(DOWN * 0.1)
        self.play(Create(edges), FadeIn(layers), FadeIn(names), run_time=2)
        for col in layers:
            self.play(*[c.animate.set_fill(YELLOW, 0.9) for c in col], run_time=0.5)
        self.wait(0.5)
        self.play(FadeOut(layers), FadeOut(edges), FadeOut(names))

        def show(step_title, rows, hold=3):
            t = T(step_title, 28, YELLOW).next_to(title, DOWN, buff=0.4)
            VGroup(*rows).arrange(DOWN, buff=0.6).move_to(DOWN * 0.8)
            self.play(FadeIn(t))
            for r in rows:
                self.play(FadeIn(r)); self.wait(0.6)
            self.wait(hold)
            self.play(FadeOut(t), *[FadeOut(r) for r in rows])

        r1 = line(T("z1 ="), M(W1, .6), M(x, .6), T("+"), M(b1, .6), T("="), M(z1, .6))
        r2 = line(T("a1 = tanh(z1) ="), M(a1, .6))
        show("1) Dense layer: 4 perceptrons (W1 is 4x3)", [r1, r2])

        r1 = line(T(f"mean = {mu:.3f},   variance = {var:.3f}"))
        r2 = line(T("a_hat = (a1 - mean) / sqrt(variance + eps) ="), M(n, .6))
        show("2) Normalization layer", [r1, r2])

        r1 = line(T("z2 ="), M(W2, .6), M(n, .6), T("+"), M(b2, .6), T("="), M(z2, .6))
        r2 = line(T("a2 = tanh(z2) ="), M(a2, .6))
        show("3) Dense layer: 3 perceptrons (W2 is 3x4)", [r1, r2])

        r1 = line(T("o ="), M(W3, .6), M(a2, .6), T("+"), M(b3, .6), T("="), M(o, .6))
        show("4) Output layer (logits)", [r1])

        r1 = line(T("y_i = exp(o_i) / sum_j exp(o_j)"))
        r2 = line(T("y_hat ="), M(p, .6), T(f"   sum = {p.sum():.2f}"))
        show("5) Softmax", [r1, r2])

        t = T("Final output: class probabilities", 28, YELLOW).next_to(title, DOWN, buff=0.4)
        bars = VGroup(*[Rectangle(width=1.0, height=max(pi * 4, 0.05), fill_opacity=0.8, color=GREEN) for pi in p])
        bars.arrange(RIGHT, buff=0.8, aligned_edge=DOWN).move_to(DOWN * 0.8)
        lbls = VGroup()
        for i, (bar, pi) in enumerate(zip(bars, p)):
            lbls.add(T(f"y{i+1}", 24).next_to(bar, DOWN, buff=0.15))
            lbls.add(T(f"{pi:.2f}", 24).next_to(bar, UP, buff=0.15))
        self.play(FadeIn(t)); self.play(GrowFromEdge(bars, DOWN), FadeIn(lbls)); self.wait(3)
