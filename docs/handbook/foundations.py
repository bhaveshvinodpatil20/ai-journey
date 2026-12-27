"""The four foundation pages: neurons, backpropagation, convolutions and attention."""

import math

from components import (
    columns,
    dot,
    equation,
    figure,
    frac,
    group,
    label,
    line,
    mi,
    mn,
    mo,
    note,
    page,
    plain,
    ring,
    sub,
    sup,
    table,
    title,
    total,
)
from kit import arrow, svg


def foundation(i, topic, blocks, source):
    return page(f"foundations-{i}", "nav", "Foundations", topic, blocks, source)


def made_up(words):
    return f'<span data-n="made-up">{words}</span>'


def network():
    """Three layers of circles, every one joined to the next layer."""
    columns_ = [(150, 4), (468, 5), (786, 3)]
    places = [[(x, 24 + 176 * (i + 0.5) / n) for i in range(n)] for x, n in columns_]
    body = ""
    for left, right in zip(places, places[1:], strict=False):
        body += "".join(line([a, b], "var(--pale)", 1.5) for a in left for b in right)
    for i, layer in enumerate(places):
        body += "".join(
            ring(x, y, 13) if i == 0 else dot(x, y, 14, "var(--navy)") for x, y in layer
        )
    names = ("Pixels", "Hidden layer", "One score per letter")
    body += "".join(
        label(x, 232, name, 600, "middle") for (x, _), name in zip(columns_, names, strict=True)
    )
    return svg(936, 240, body, label="A network with one hidden layer")


def neurons():
    softmax = equation(
        "F.2",
        sub(mi("p"), mi("i")),
        mo("="),
        frac(
            sup(mi("e"), sub(mi("z"), mi("i"))),
            group(total(mi("j")), sup(mi("e"), sub(mi("z"), mi("j")))),
        ),
    )
    blocks = [
        title("A neuron is a weighted sum", "A neural network is many small sums in layers. Between the layers, a simple bend makes it more than one big sum."),
        figure("Figure F.1", network(), "Illustrative. Every line is a weight. Our first network for Akshar is built like this, with 1,024 pixels, 512 hidden neurons and 46 scores."),
        columns(
            equation("F.1", mi("a"), mo("="), mi("max"), mo("(", big=True), mn("0"), mo(","), total(mi("i")), sub(mi("w"), mi("i")), sub(mi("x"), mi("i")), mo("+"), mi("b"), mo(")", big=True)),
            "<p><b>One neuron with ReLU.</b> Multiply each input by its weight, add a bias, and cut off everything below zero.</p>",
            "500px 1fr", rule=True, align="center",
        ),
        columns(
            softmax,
            "<p><b>Softmax</b> turns the last scores into probabilities. They are all positive and add up to one.</p>",
            "500px 1fr", rule=True, align="center",
        ),
        plain(
            "Why the bend matters",
            "Without ReLU, two layers would collapse into one: a sum of sums is still a sum. With it, the network can build "
            "corners and curves out of straight pieces.",
        ),
        note("Interview angle", "<b>“How many weights does it have?”</b> Inputs times outputs plus one bias for each output, layer by layer. For our network that gives 548,398."),
    ]  # fmt: skip
    return foundation(1, "Neurons", blocks, "01-akshar/README.md and 01-akshar/MODEL_CARD_MLP.md")


def valley():
    """Illustrative: a loss curve and five steps of gradient descent."""

    def height(w):
        return 0.5 * (w - 3) ** 2

    def at(w):
        return 60 + w * 136, 196 - height(w) * 38

    body = line([at(0.05 * i) for i in range(0, 121)], "var(--pale)", 4)
    steps, w = [], 0.15
    for _ in range(5):
        steps.append(w)
        w -= 0.45 * (w - 3)
    points = [at(w) for w in steps]
    for a, b in zip(points, points[1:], strict=False):
        gap = 10 / math.dist(a, b)  # stop at the edge of the next dot
        end = tuple(q - (q - p) * gap for p, q in zip(a, b, strict=True))
        body += arrow([a, end], "var(--navy)", 2.5, 9)
    body += ring(*points[0], 9) + "".join(dot(x, y, 8, "var(--navy)") for x, y in points[1:])
    body += line([(40, 214), (900, 214)], "var(--navy)", 1.5)
    body += label(110, 34, "start: a large mistake", 600) + label(
        468, 150, "lowest loss", 600, "middle"
    )
    body += label(900, 242, "value of one weight", anchor="end", fill="var(--ink2)")
    return svg(936, 250, body, label="Gradient descent on a curve")


def backprop():
    def partial(a, b):
        return frac(group(mo("∂"), a), group(mo("∂"), b))

    loss, w, z, a = mi("L"), mi("w"), mi("z"), mi("a")
    blocks = [
        title("Learning is rolling downhill", "The loss measures how wrong the network is. Training changes every weight a little, in the direction that lowers the loss."),
        figure("Figure F.2", valley(), "Illustrative. Each step goes downhill. The slope gets flatter, so the steps get smaller."),
        columns(
            equation("F.3", w, mo("←"), w, mo("−"), mi("η"), partial(loss, w)),
            "<p><b>Gradient descent.</b> η is the learning rate. Too large, and it jumps over the valley. Too small, and it takes for ever.</p>",
            "460px 1fr", rule=True, align="center",
        ),
        columns(
            equation("F.4", partial(loss, w), mo("="), partial(loss, a), mo("·"), partial(a, z), mo("·"), partial(z, w)),
            "<p><b>Backpropagation</b> is the chain rule: send the blame back, layer by layer, and reuse what you already know.</p>",
            "460px 1fr", rule=True, align="center",
        ),
        plain(
            "An example with small numbers",
            made_up("A weight is 0.50, the slope is 2 and the learning rate is 0.1. The new weight is 0.50 − 0.1 × 2 = 0.30.")
            + " Do that for every weight, with a few images at a time, and you have stochastic gradient descent (SGD).",
        ),
        note("Interview angle", "<b>“How do you test backpropagation that you wrote yourself?”</b> Nudge one weight and compare the change in the loss with your gradient. Our check first showed a gap of 0.06: the nudge had crossed the corner of ReLU, where there is no slope."),
    ]  # fmt: skip
    return foundation(2, "Backpropagation", blocks, "01-akshar/README.md, What we did not expect")


def sliding():
    """Illustrative: a 6 x 6 picture with an upright stroke, a 3 x 3 filter and its map."""
    s, body = 36, ""
    picture = [[1 if c in (2, 3) else 0 for c in range(6)] for _ in range(6)]
    kernel = [[-1, 1, 0]] * 3
    for r in range(6):
        for c in range(6):
            fill = "var(--navy)" if picture[r][c] else "var(--hair)"
            body += (
                f'<rect x="{c * s}" y="{r * s}" width="{s - 2}" height="{s - 2}" fill="{fill}"/>'
            )
    body += f'<rect x="{s - 2}" y="{s - 2}" width="{3 * s + 2}" height="{3 * s + 2}" fill="none" stroke="#A95629" stroke-width="5"/>'
    for r in range(3):
        for c in range(3):
            x, y = 372 + c * 54, 27 + r * 54
            body += f'<rect x="{x}" y="{y}" width="52" height="52" fill="none" stroke="var(--navy)" stroke-width="1.5"/>'
            body += label(
                x + 26, y + 34, str(kernel[r][c]).replace("-", "−"), 600, "middle", kind="made-up"
            )
    for r in range(4):
        for c in range(4):
            value = sum(kernel[i][j] * picture[r + i][c + j] for i in range(3) for j in range(3))
            fill = "#A95629" if value > 0 else "var(--navy)" if value < 0 else "var(--hair)"
            x, y = 700 + c * 54, r * 54
            body += f'<rect x="{x}" y="{y}" width="52" height="52" fill="{fill}"/>'
            ink = "#FFFFFF" if value else "var(--navy)"
            body += label(
                x + 26, y + 34, str(value).replace("-", "−"), 600, "middle", ink, "made-up"
            )
    body += arrow([(236, 108), (350, 108)], "var(--navy)", 2, 10) + arrow(
        [(554, 108), (680, 108)], "var(--navy)", 2, 10
    )
    for x, words in ((107, "Picture"), (452, "Filter"), (807, "Feature map")):
        body += label(x, 246, words, 600, "middle")
    return svg(936, 252, body, label="A filter slides over a picture")


def convolutions():
    size = [
        ("Fully connected (NumPy)", "548,398", "95.20%"),
        ("Convolutional (PyTorch)", "292,814", "99.48%"),
    ]
    i, j, m, n = (mi(x) for x in "ijmn")
    blocks = [
        title("One small filter, used everywhere", "A stroke is a stroke, wherever it is in the picture. A convolution learns it once and looks for it at every position."),
        figure("Figure F.3", sliding(), "Illustrative. The filter compares neighbours. It answers strongly at the left edge of the stroke, and with a minus at the right edge."),
        columns(
            equation("F.5", sub(mi("s"), group(i, j)), mo("="), total(group(m, mo(","), n)), sub(mi("k"), group(m, n)), sub(mi("x"), group(i, mo("+"), m, mo(","), j, mo("+"), n))),
            "<p><b>Convolution.</b> Lay the filter k on the picture x, multiply, add up, move on by one pixel.</p>",
            "520px 1fr", rule=True, align="center",
        ),
        table("Table F.1", "Fewer weights and better answers, on the same letters (Akshar).", ("Network", "Weights", "Test accuracy"), size, numeric=(1, 2)),
        columns(
            plain("Pooling and depth", "Pooling keeps the strongest answer of each small square. So later layers see more of the picture: first strokes, then curves, then letters."),
            plain("Transfer learning", "The first layers learn edges and colours that many tasks need. So take a trained network and teach only its last part your classes."),
            rule=True,
        ),
        note("Interview angle", "<b>“Why a CNN for images?”</b> It shares its weights over all positions, so it has fewer of them, and a letter that moves a little is still the same letter."),
    ]  # fmt: skip
    return foundation(3, "Convolutions", blocks, "01-akshar/README.md, Results")


def looking():
    """Illustrative: how strongly the word 'band' looks at the other words of two requests."""
    body = ""
    for row, (words, weights) in enumerate(
        ((("light", "band", "karo"), (0.7, 0.2, 0.1)), (("awaaz", "band", "karo"), (0.7, 0.2, 0.1)))
    ):
        top, x0 = 78, 40 + row * 480
        xs = [x0 + 60 + i * 140 for i in range(3)]
        for x, word, weight in zip(xs, words, weights, strict=True):
            strong = word == "band"
            body += f'<rect x="{x - 56}" y="{top}" width="112" height="46" fill="{"var(--navy)" if strong else "var(--hair)"}"/>'
            body += label(x, top + 31, word, 600, "middle", "#FFFFFF" if strong else "var(--navy)")
            if not strong:
                middle, side = (x + xs[1]) / 2, 1 if x > xs[1] else -1
                points = [
                    (xs[1] + side * 10 + (x - xs[1]) * t, top - 6 - 58 * math.sin(math.pi * t))
                    for t in (i / 24 for i in range(25))
                ]
                body += line(points, "#A95629", 2 + 9 * weight)
                body += label(middle, top - 46 if weight < 0.5 else top - 48, "", 600)
        meaning = ("“turn off the light”", "“turn off the sound”")[row]
        body += label(xs[1], top + 82, meaning, 400, "middle", "var(--ink2)")
    return svg(936, 168, body, label="The word band looks at light and at awaaz")


def attention():
    q, k, v = mi("Q"), sup(mi("K"), mi("T")), mi("V")
    kinds = [
        ("Encoder: reads", "MuRIL in Bhasha Bodh", "Sorts a request into 60 intents"),
        (
            "Decoder: writes",
            "Qwen3.5-4B in Samvidhan Saathi",
            "Answers from the Articles it is given",
        ),
        ("Encoder and decoder", "Whisper in Awaaz", "Hears speech, writes text"),
        ("On image features", "RT-DETRv2 in Sadak Suraksha", "Gives one finished list of boxes"),
    ]
    blocks = [
        title("Attention: words that look at each other", "A transformer reads all words at once. Each word asks the others: which of you matter for my meaning?", 50),
        figure("Figure F.4", looking(), "Illustrative. “Band karo” means “turn off”. What to turn off is in another word, so “band” has to look there. A thicker line is a larger weight."),
        columns(
            equation("F.6", mi("softmax"), "<mspace width='.1em'></mspace>", mo("(", big=True), frac(group(q, k), f"<msqrt>{mi('d')}</msqrt>"), mo(")", big=True), v, size=40),
            "<p><b>Attention.</b> Q is what a word looks for, K is what a word offers, V is what it passes on. The root of d keeps the scores in a good range.</p>",
            "420px 1fr", rule=True, align="center",
        ),
        table("Table F.2", "The same idea in four of our projects.", ("Kind", "Model", "What it does"), kinds),
        plain("Tokens, not words", "The models read pieces of words. In our Constitution app, the same question takes 9 tokens in English and 14 in Hindi. So Hindi costs more time."),
        note("Interview angle", "<b>“Why did transformers replace RNNs?”</b> An RNN reads word by word and slowly forgets. Attention links any two words directly, and all words can be computed in parallel. The price: the work grows with the square of the length."),
    ]  # fmt: skip
    return foundation(
        4, "Transformers", blocks, "05-bhasha-bodh/README.md and 06-samvidhan-saathi/README.md"
    )


PAGES = {
    "foundations-1": neurons,
    "foundations-2": backprop,
    "foundations-3": convolutions,
    "foundations-4": attention,
}
