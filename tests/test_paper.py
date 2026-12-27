"""A preflight paper must describe the study without asserting measured model strength."""
from pypdf import PdfReader

from go_study.paper import manuscript
from go_study.reports import collect
from go_study.visuals import figures


def test_pending_paper(tmp_path):
    data = collect([])
    figures(data,tmp_path)
    manuscript(data,tmp_path/"paper.pdf",tmp_path)
    reader = PdfReader(tmp_path/"paper.pdf")
    pages = [p.extract_text() for p in reader.pages]
    assert len(pages)>=5 and "reinforcement learning" in pages[0].lower()
    assert "Hypercurious Lab" in pages[0] and "burian.lib@gmail.com" in pages[0]
    assert "pending" in " ".join(pages).lower()
    assert "m = ∑ k r(k)" in " ".join(pages)
    assert "Codex" in pages[-1] and not any("Codex" in p for p in pages[:-1])
    assert sum(len(p.get("/Annots",[])) for p in reader.pages)>=12
