"""Regression checks for the audited snapshot. Never load a model or probe the device."""
import json
import re
import subprocess
from collections import Counter
from copy import deepcopy

import pymupdf
import pytest

from go_study.readme import verdict
from go_study.records import read_json
from go_study.registry import RESULTS, ROOT


def test_draw_scope_and_readable_pdf_equation():
    """Direct play had a draw even though both searched matches were decisive."""
    data = read_json(RESULTS / "study.json")
    if data["duel"]["scores"]["direct"]["draws"]:
        assert "The completed matches had no draws." not in verdict(data)
    with pymupdf.open(ROOT / "reports/paper.pdf") as pdf:
        pages = [p.get_text() for p in pdf]
    assert all("\x00" not in p and "\ufffd" not in p for p in pages)
    assert any("N(a) w(a)" in p for p in pages)


def test_identical_figure_reproduces_across_checkout_paths(tmp_path):
    """Same image, different source directories, byte-identical ReportLab output."""
    from go_study.paper import Paper

    def render(folder):
        folder.mkdir()
        figure = folder / "training.png"
        figure.write_bytes((ROOT / "docs/assets/training.png").read_bytes())
        pdf = folder / "study.pdf"
        doc = Paper(pdf, "29 December 2026")
        doc.page("Training")
        doc.figure(figure, 850 / 1440)
        doc.finish()
        return pdf.read_bytes()

    assert render(tmp_path / "source") == render(tmp_path / "archive")


def test_replay_totals_and_identity_are_checked():
    """Reject missing cases or impossible partitions before publishing a reassuring summary."""
    from go_study.review_evidence import evidence

    raw = read_json(RESULTS / "checks/independent-go.json")
    cpu = read_json(RESULTS / "checks/cpu-readout.json")
    assert evidence(raw, cpu)["games"] == sum(row["games"] for row in raw["archives"])
    broken = deepcopy(raw)
    broken["totals"]["sampled_known_loss"] += 1
    with pytest.raises(ValueError):
        evidence(broken, cpu)
    cpu["cases"].pop()
    with pytest.raises(ValueError):
        evidence(raw, cpu)


def preservation():
    """Compare the publication to the immutable pre-review tree, including repeated assets."""
    baseline = "9d94b7c345068c8229ecbbdb3051c63c0d796c83"

    def previous(path):
        return subprocess.check_output(["git", "show", f"{baseline}:{path}"], cwd=ROOT)

    old = previous("README.md").decode()
    current = (ROOT / "README.md").read_text(encoding="utf-8")
    for pattern in (r"!\[[^\]]+\]\((.+?)\)", r"\]\(([^ )]+)\)", r"^#+ .*$", r"^<!-- .* -->$"):
        before, after = (Counter(re.findall(pattern, s, re.MULTILINE)) for s in (old, current))
        assert not before - after, before - after
        print(pattern, sum(before.values()), "retained in", sum(after.values()))

    def inventory(doc):
        # Compare actual embedded image contents even when the PDF object numbering changes.
        # https://pymupdf.readthedocs.io/en/latest/page.html#Page.get_image_info
        images = Counter(i["digest"] for page in doc for i in page.get_image_info(hashes=True))
        urls = Counter(a["uri"] for page in doc for a in page.get_links() if "uri" in a)
        return images, urls

    with pymupdf.open(stream=previous("reports/paper.pdf"), filetype="pdf") as source:
        images, links = inventory(source)
    with pymupdf.open(ROOT / "reports/paper.pdf") as paper:
        new_images, new_links = inventory(paper)
        assert not images - new_images and not links - new_links
        print("PDF images and links retained", sum(images.values()), sum(links.values()))
    raw = (RESULTS / "study.json").read_bytes()
    assert raw == (ROOT / "docs/data/study.json").read_bytes()
    data = json.loads(raw)
    del data["review"]
    assert data == json.loads(previous("results/study.json"))


if __name__ == "__main__":
    # Only the historical comparison needs a full Git checkout.
    if not __debug__:
        raise RuntimeError("Enable assertions for preservation checks")
    preservation()
