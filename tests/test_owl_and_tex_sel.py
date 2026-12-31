"""Automated OWL SPEC.md structural compliance, TeX-above-SEL rule, and Thoughtscape hygiene suite."""
from __future__ import annotations

import ast
import pathlib
import re


ROOT = pathlib.Path(__file__).resolve().parent.parent
OWL = ROOT / "owl"

ALLOWED_SECTIONS = {
    "product": {"## components", "## behaviors", "## constraints"},
    "component": {"## state", "## capabilities", "## interfaces", "## invariants"},
    "behavior": {"## flow", "## failure modes"},
}
VALID_TAGS = {"unclear", "not-implemented", "partial", "deprecated"}
MISHEARD_SUFFIXES = ("skate", "space", "-scape", " state", "state")


def test_owl_spec_structure_and_zero_orphans():
    """Verify 100% alignment of owl/** with /Users/jamescouch/dev/owl/SPEC.md."""
    product = OWL / "product.md"
    assert product.is_file(), "owl/product.md is required"
    all_owl = sorted(OWL.rglob("*.md"))

    # 1. Lowercase hyphenated filenames only
    for path in all_owl:
        assert re.fullmatch(r"[a-z0-9-]+\.md", path.name), f"Non-SPEC filename: {path}"

    # 2. product.md links to every other file in owl/ (0 orphan files, 0 broken links)
    prod_text = product.read_text()
    linked_from_product = set()
    for target in re.findall(r"\[[^\]]+\]\(([^)]+\.md)\)", prod_text):
        resolved = (OWL / target).resolve()
        assert resolved.is_file(), f"Broken link in owl/product.md: {target}"
        linked_from_product.add(resolved)
    others = {p.resolve() for p in all_owl if p.resolve() != product.resolve()}
    orphans = others - linked_from_product
    assert not orphans, f"Orphan owl/ files not linked from owl/product.md: {orphans}"

    # 3. Every cross-file markdown link inside owl/** resolves cleanly
    for path in all_owl:
        no_code = re.sub(r"`[^`]*`", "", re.sub(r"```.*?```", "", path.read_text(), flags=re.S))
        for target in re.findall(r"\[[^\]]+\]\(([^)#]+)\)", no_code):
            if "://" in target:
                continue
            resolved = (path.parent / target).resolve()
            assert resolved.exists(), f"Broken link in {path}: {target}"

    # 4. Title `# lowercase-name`, one-sentence lead summary, valid sections, numbered behavior flows, valid status tags
    for path in all_owl:
        text = path.read_text()
        lines = text.splitlines()
        assert lines, f"Empty file: {path}"

        expected_title = "# ofinance" if path.name == "product.md" else f"# {path.stem}"
        assert lines[0].strip() == expected_title, f"{path}: expected '{expected_title}', got '{lines[0]}'"

        # Extract lead block between line 1 and first `## ` heading (ignoring fenced code blocks)
        in_fence = False
        first_h2_idx = None
        h2_headings = []
        for idx, ln in enumerate(lines[1:], start=1):
            if ln.strip().startswith("```"):
                in_fence = not in_fence
                continue
            if not in_fence and ln.startswith("## "):
                if first_h2_idx is None:
                    first_h2_idx = idx
                h2_headings.append(ln.strip())

        lead_lines = lines[1:first_h2_idx] if first_h2_idx is not None else lines[1:]
        lead = " ".join(s.strip() for s in lead_lines if s.strip())
        assert lead and lead.endswith("."), f"{path}: missing one-sentence lead summary ending with '.'"
        # Single sentence check (ignoring `.sel` / `.md` / `.QFX` / decimal dots)
        cleaned_lead = re.sub(r"\.[a-zA-Z0-9]+", "", lead[:-1])
        assert ". " not in cleaned_lead, f"{path}: lead summary should be one sentence: {lead!r}"

        rel = path.relative_to(OWL)
        role = (
            "product"
            if rel.as_posix() == "product.md"
            else "constraints"
            if rel.as_posix() == "constraints.md"
            else "component"
            if rel.parts[0] == "components"
            else "behavior"
        )
        if role in ALLOWED_SECTIONS:
            invalid = set(h2_headings) - ALLOWED_SECTIONS[role]
            assert not invalid, f"{path} ({role}) has non-SPEC sections: {invalid}"

        if role == "behavior" and "## flow" in h2_headings:
            m = re.search(r"^## flow\s*\n(.*?)(?=^## |\Z)", text, flags=re.M | re.S)
            assert m, f"{path}: empty ## flow"
            numbered = re.findall(r"^(\d+)\.\s+", m.group(1), flags=re.M)
            assert [int(n) for n in numbered] == list(range(1, len(numbered) + 1)) and len(numbered) >= 3, (
                f"{path}: ## flow must be sequential numbered steps 1..N, got {numbered}"
            )

        # Validate status tags outside fenced code blocks and markdown links
        stripped_code = re.sub(r"```.*?```", "", text, flags=re.S)
        stripped_code = re.sub(r"`[^`]*`", "", stripped_code)
        for tag_match in re.finditer(r"\[([a-z-]+):\s*([^\]]+)\]", stripped_code):
            tag_name, reason = tag_match.group(1), tag_match.group(2).strip()
            assert tag_name in VALID_TAGS, f"{path}: unknown OWL tag [{tag_name}: ...]"
            assert len(reason) >= 5, f"{path}: OWL tag [{tag_name}: ...] missing explanation"


def test_tex_above_sel_rule_across_all_markdown_files():
    """Every ```sel block in README.md, owl/**, tools/**, and docs/** MUST have a ```math block directly above it."""
    md_files = sorted(p for p in ROOT.rglob("*.md") if ".git" not in p.parts)
    fence_re = re.compile(r"```([a-zA-Z0-9_-]*)\n(.*?)```", re.S)

    readme_sel_count = 0
    owl_sel_count = 0
    total_sel_count = 0

    for path in md_files:
        text = path.read_text()
        blocks = list(fence_re.finditer(text))
        for idx, blk in enumerate(blocks):
            lang = blk.group(1).strip().lower()
            if lang != "sel":
                continue
            total_sel_count += 1
            if path == ROOT / "README.md":
                readme_sel_count += 1
            elif OWL in path.parents:
                owl_sel_count += 1

            assert idx > 0, f"{path}: ```sel block appears at start of file without a preceding ```math block"
            prev = blocks[idx - 1]
            prev_lang = prev.group(1).strip().lower()
            between = text[prev.end():blk.start()]
            assert prev_lang == "math", (
                f"{path}: ```sel block must be preceded by ```math, found ```{prev_lang}"
            )
            assert between.strip() == "", (
                f"{path}: ```math block must sit directly above ```sel (found intervening text: {between.strip()!r})"
            )
            assert prev.group(2).strip() != "", f"{path}: empty ```math block above ```sel"
            assert blk.group(2).strip() != "", f"{path}: empty ```sel block"

    assert readme_sel_count >= 1, "README.md must document at least one TeX + SEL symbolic law pair"
    assert owl_sel_count >= 3, "owl/** must document TeX + SEL symbolic invariants"
    assert total_sel_count >= 5


def test_thoughtscape_naming_and_oledger_offline_hygiene():
    """Never allow misheard studio name variants or network imports in oLedger."""
    for path in ROOT.rglob("*"):
        if not path.is_file() or ".git" in path.parts or path.suffix in {".png", ".pyc", ".sqlite"}:
            continue
        try:
            content = path.read_text(errors="ignore").lower()
        except OSError:
            continue
        for sfx in MISHEARD_SUFFIXES:
            bad = "thought" + sfx
            assert bad not in content, f"Misheard studio variant {bad!r} found in {path}"

    oledger_src = (ROOT / "tools" / "oledger" / "oledger.py").read_text()
    tree = ast.parse(oledger_src)
    banned_net = {"socket", "urllib", "urllib3", "http", "requests", "httpx", "aiohttp", "ftplib", "smtplib"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in banned_net, f"Network import {alias.name} in oledger.py"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in banned_net, f"Network import {node.module} in oledger.py"
