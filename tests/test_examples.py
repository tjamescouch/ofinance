"""Every example folder is complete, its deck solves, and the links and preview tags point at what they should."""
import base64
import math
import re
import struct

import pytest

import js
import ofinance as f

EXAMPLES = js.ROOT / "examples"
NAMES = sorted(p.name for p in (EXAMPLES / "files").iterdir() if p.is_dir())
LIVE = "https://tjamescouch.github.io/ofinance/"


def linked(text: str) -> list[str]:
    """The decks that the page links in `text` carry."""
    return [base64.urlsafe_b64decode(x + "=" * (-len(x) % 4)).decode() for x in re.findall(re.escape(LIVE) + r"#deck=([\w-]+)", text)]


def png_size(path) -> tuple[int, int]:
    head = path.read_bytes()[:24]
    assert head[:8] == b"\x89PNG\r\n\x1a\n", path
    return struct.unpack(">II", head[16:])


@pytest.mark.parametrize("name", NAMES)
def test_an_example_is_complete_and_its_deck_solves(name):
    folder = EXAMPLES / "files" / name
    assert {p.name for p in folder.iterdir() if p.name != ".DS_Store"} == {f"{name}.deck", "README.md", f"{name}.png"}
    text, about = (folder / f"{name}.deck").read_text(), (folder / "README.md").read_text()
    assert png_size(folder / f"{name}.png") == (1280, 720)
    assert re.search(rf"!\[[^\]]{{40,}}\]\({name}\.png\)", about), "the picture needs alt text"
    assert linked(about) == [text] and text.rstrip() in about
    assert f"\ndef {name}(deck)" in (EXAMPLES / "make_images.py").read_text()
    deck = f.parse(text)
    assert all(math.isfinite(leg["best"]["PV"]) for leg in f.price(deck)["legs"].values())
    if deck.get("calibrate"):
        assert f.calibrate(deck)["rms_bps"] < 50


def test_the_gallery_shows_every_example_and_opens_its_deck():
    page = (EXAMPLES / "README.md").read_text()
    shown = re.findall(r'<a href="files/(\w+)/README\.md"><img src="files/(\w+)/(\w+)\.png" width="220" alt="[^"]{40,}">', page)
    assert sorted(shown) == [(n, n, n) for n in NAMES]
    assert linked(page) == [(EXAMPLES / "files" / n / f"{n}.deck").read_text() for n, _, _ in shown]


def test_the_readme_opens_with_a_picture_and_the_page_has_a_preview():
    top = "\n".join((js.ROOT / "README.md").read_text().splitlines()[:10])
    hero = re.search(r"\((examples/files/\w+/\w+\.png)\)", top)
    assert hero and (js.ROOT / hero[1]).is_file() and f"[Open it in your browser]({LIVE})" in top
    page = (js.ROOT / "viewer" / "index.html").read_text()
    tags = dict(re.findall(r'<meta (?:property|name)="((?:og|twitter):[\w:]+)" content="([^"]+)">', page))
    assert tags["og:image"] == tags["twitter:image"] == LIVE + "social-preview.png" and tags["twitter:card"] == "summary_large_image"
    assert png_size(js.ROOT / "viewer" / "social-preview.png") == (int(tags["og:image:width"]), int(tags["og:image:height"])) == (1280, 640)
