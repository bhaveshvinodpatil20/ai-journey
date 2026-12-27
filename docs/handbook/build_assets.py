"""Draws the three pictures of the home README, in the theme of the handbook.

    python docs/handbook/build_assets.py

Writes hero.png, gallery.png and results.png to docs/assets, and one thumbnail per Space to docs/hub/assets. Every number comes from the README of its project.
"""

from base64 import b64encode
from html import escape
from io import BytesIO

from kit import PROJECTS, type_name
from PIL import Image
from playwright.sync_api import sync_playwright
from render import HERE, launch, stylesheet

ROOT = HERE.parents[1]
OUT = ROOT / "docs" / "assets"
HUB = ROOT / "docs" / "hub" / "assets"
WIDTH = 1600

TITLE = "AI Journey"
PITCH = (
    "Eight live deep-learning demos for India, from handwriting to Hindi speech, and a capstone."
)
GALLERY = "Eight live demos and a prototype"
FACTS = (("8", "live demos"), ("14", "models on the Hub"), ("1", "capstone prototype"))
COLUMNS, CARDS = 3, 3
RESULTS = {
    "01": ("95.20 → 99.48%", "accuracy on handwritten letters, from NumPy by hand to a CNN"),
    "02": ("98.6% → 28.8%", "accuracy from lab photos to real fields: why we test outside the lab"),
    "03": ("607 vs 25", "valid and different kolams of 1,000, VAE against GAN"),
    "04": ("0.208", "mAP@0.5 on Indian roads: one in five damages found"),
    "05": ("0.217 → 0.850", "accuracy on Hinglish, from counting words to MuRIL"),
    "06": ("0.00 → 0.73", "Hindi Recall@5, from keywords to embeddings with a reranker"),
    "07": ("0.806 → 0.261", "word error rate in Hindi, after 27 minutes of training"),
    "08": ("0.6 vs 30 ms", "per decision, network against a genetic algorithm. A tie on time"),
    "09": (
        "10 of 10",
        "unsafe questions refused. Prototype: its public index misses the citation target",
    ),
}

CSS = """
body { margin: 0; background: var(--cream); }
.art { box-sizing: border-box; width: 1600px; background: var(--cream); color: var(--navy);
  font-family: var(--font); padding: 64px 72px; border-top: 14px solid var(--navy); }
.art h1 { font-size: 118px; line-height: 1; letter-spacing: -4px; font-weight: 800; margin: 0; }
.art h2 { font-size: 54px; letter-spacing: -1.4px; font-weight: 800; margin: 0; }
.art p { margin: 0; line-height: 1.4; }
.sub { font-size: 27px; color: var(--ink2); }
.hero { display: grid; grid-template-columns: 1fr 520px; gap: 80px; align-items: center; }
.hero .pitch { font-size: 36px; margin: 28px 0 34px; }
.facts { display: flex; gap: 44px; border-top: 2px solid var(--navy); padding-top: 24px; }
.facts b { display: block; font-size: 46px; font-weight: 800; letter-spacing: -1px; }
.facts span { font-size: 25px; color: var(--ink2); }
.who { font-size: 27px; font-weight: 600; margin-top: 30px !important; }
.index div { display: grid; grid-template-columns: 58px 1fr; padding: 11px 0; border-bottom: 1px solid var(--rule);
  font-size: 28px; font-weight: 600; }
.index b { color: var(--c); font-weight: 800; }
.grid { display: grid; gap: 34px 30px; margin-top: 38px; }
.shot { border: 1.5px solid var(--rule); border-top: 8px solid var(--c); background: #fff; }
.shot img { display: block; width: 100%; aspect-ratio: 4 / 3; object-fit: cover; object-position: top; }
.name { font-size: 29px; font-weight: 800; margin-top: 12px !important; }
.name i { font-style: normal; color: var(--c); }
.kind { font-size: 24px; color: var(--ink2); }
.card { border-top: 5px solid var(--c); padding-top: 16px; }
.big { font-size: 48px; font-weight: 800; letter-spacing: -2px; line-height: 1.1 !important; color: var(--c); white-space: nowrap; }
.what { font-size: 25px; color: var(--ink2); margin-top: 6px !important; line-height: 1.35 !important; }
.thumb { box-sizing: border-box; width: 1200px; height: 630px; padding: 50px 56px; background: var(--cream); color: var(--navy);
  font-family: var(--font); border-top: 14px solid var(--c); display: grid; grid-template-columns: 430px 1fr; gap: 50px;
  align-items: center; }
.thumb p { margin: 0; }
.thumb h2 { font-size: 62px; line-height: 1.05; letter-spacing: -2px; font-weight: 800; margin: 6px 0 34px; }
"""


def picture(m):
    image = Image.open(ROOT / PROJECTS[m][-1] / "screenshot.png").convert("RGB")
    image.thumbnail((900, 4000))
    buffer = BytesIO()
    image.save(buffer, "PNG")
    return "data:image/png;base64," + b64encode(buffer.getvalue()).decode()


def label(m):
    return f'<p class="name"><i>{m}</i> {escape(PROJECTS[m][0])}</p>'


def hero():
    index = "".join(
        f'<div class="t-{PROJECTS[m][1]}"><b>{m}</b>{escape(PROJECTS[m][0])}</div>' for m in RESULTS
    )
    facts = "".join(f"<p><b>{big}</b><span>{small}</span></p>" for big, small in FACTS)
    return (
        f'<div class="art hero" id="hero"><div><h1>{TITLE}</h1><p class="pitch">{PITCH}</p>'
        f'<div class="facts">{facts}</div><p class="who">Raj Patil and Bhavesh Patil</p></div>'
        f'<div class="index">{index}</div></div>'
    )


def gallery():
    cells = "".join(
        f'<div class="t-{PROJECTS[m][1]}"><div class="shot"><img src="{picture(m)}"></div>{label(m)}'
        f'<p class="kind">{type_name(PROJECTS[m][1])}</p></div>'
        for m in RESULTS
    )
    return (
        f'<div class="art" id="gallery"><h2>{GALLERY}</h2>'
        f'<div class="grid" style="grid-template-columns: repeat({COLUMNS}, 1fr)">{cells}</div></div>'
    )


def results():
    cells = "".join(
        f'<div class="card t-{PROJECTS[m][1]}"><p class="big">{big}</p>{label(m)}<p class="what">{what}</p></div>'
        for m, (big, what) in RESULTS.items()
    )
    return (
        '<div class="art" id="results"><h2>Results at a glance</h2>'
        '<p class="sub" style="margin-top: 10px">One honest headline number per project. '
        "The limits are in each project’s README.</p>"
        f'<div class="grid" style="grid-template-columns: repeat({CARDS}, 1fr); gap: 44px 40px">{cells}</div></div>'
    )


def thumbnail(m):
    """What the Hub and social networks show for a Space: 1200 x 630."""
    big, what = RESULTS[m]
    return (
        f'<div class="thumb t-{PROJECTS[m][1]}" id="thumb-{m}"><div><p class="kind">{type_name(PROJECTS[m][1])}</p>'
        f'<h2>{escape(PROJECTS[m][0])}</h2><p class="big">{big}</p><p class="what">{what}</p>'
        f'<p class="who">Raj Patil and Bhavesh Patil</p></div><div class="shot"><img src="{picture(m)}"></div></div>'
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    HUB.mkdir(parents=True, exist_ok=True)
    html = f"<style>{stylesheet()}{CSS}</style>{hero()}{gallery()}{results()}{''.join(map(thumbnail, RESULTS))}"
    with sync_playwright() as playwright:
        browser = launch(playwright)
        tab = browser.new_page(viewport={"width": WIDTH, "height": 1000})
        tab.set_content(html)
        tab.evaluate("document.fonts.ready")
        wide = tab.evaluate(
            "[...document.querySelectorAll('.art *')].filter(e => e.scrollWidth > e.clientWidth + 2 && e.clientWidth).map(e => e.innerText)"
        )
        assert not wide, wide
        for name in ("hero", "gallery", "results"):
            shot = Image.open(BytesIO(tab.locator(f"#{name}").screenshot())).convert("RGB")
            path = OUT / f"{name}.png"
            dither = Image.Dither.FLOYDSTEINBERG if name == "gallery" else Image.Dither.NONE
            shot.quantize(256, dither=dither).save(path, optimize=True)
            print(
                path.relative_to(ROOT).as_posix(), shot.size, f"{path.stat().st_size / 1000:.0f} kB"
            )
        for m in RESULTS:
            shot = Image.open(BytesIO(tab.locator(f"#thumb-{m}").screenshot())).convert("RGB")
            path = HUB / f"{PROJECTS[m][-1][3:]}.png"
            shot.quantize(256).save(path, optimize=True)
            print(
                path.relative_to(ROOT).as_posix(), shot.size, f"{path.stat().st_size / 1000:.0f} kB"
            )
        browser.close()


if __name__ == "__main__":
    main()
