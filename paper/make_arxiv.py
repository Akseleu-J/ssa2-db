"""Build the arXiv submission of the SSA2 preprint (paper/dist/, not tracked).

  1. regenerate tables and figure, run the claims audit (stop on any failure)
  2. pack main.tex, tables/*.tex and figures/length_7b.pdf into ssa2-preprint-v1-src.zip (what arXiv compiles)
  3. compile the zip's content in an empty folder twice with pdflatex: the archive must be self-contained
  4. write the PDF, the plain-text abstract for the arXiv form (<= 1920 characters) and SHA256SUMS

Usage: python paper/make_arxiv.py
"""
import hashlib
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

PAPER = pathlib.Path(__file__).resolve().parent
DIST = PAPER / "dist"
NAME = "ssa2-preprint-v2"
FILES = ["main.tex", *[f"tables/{p.name}" for p in sorted((PAPER / "tables").glob("*.tex"))], "figures/length_7b.pdf"]


def run(*cmd, cwd=PAPER.parent):
    r = subprocess.run([sys.executable, "-X", "utf8", *cmd], cwd=cwd)
    if r.returncode:
        sys.exit(f"failed: {' '.join(cmd)}")


def plain_abstract(tex):
    a = tex[tex.index("\\begin{abstract}") + len("\\begin{abstract}"):tex.index("\\end{abstract}")]
    for x, y in (("\\,", " "), ("$\\times$", "x"), ("$+", "+"), ("$-", "-"), ("$", ""), ("--", "-"), ("2^{20}", "2^20"), ("\\%", "%")):
        a = a.replace(x, y)
    return re.sub(r"\s+", " ", a).strip()


def main():
    run("paper/make_tables.py")
    run("paper/make_tables.py", "--check")
    run("paper/make_figures.py")
    run("paper/audit_claims.py")
    DIST.mkdir(exist_ok=True)
    src = DIST / f"{NAME}-src.zip"
    with zipfile.ZipFile(src, "w", zipfile.ZIP_DEFLATED) as z:
        for f in FILES:
            z.write(PAPER / f, f)
    with tempfile.TemporaryDirectory() as tmp:
        zipfile.ZipFile(src).extractall(tmp)
        for _ in range(2):
            r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], cwd=tmp, capture_output=True, text=True)
            if r.returncode:
                sys.exit("pdflatex failed on the archive:\n" + r.stdout[-2000:])
        log = pathlib.Path(tmp, "main.log").read_text(encoding="latin-1")
        bad = [m for m in ("undefined", "Overfull", "Citation") if re.search(rf"Warning.*{m}|{m} \\hbox", log)]
        pages = re.search(r"Output written on main.pdf \((\d+) pages", log).group(1)
        shutil.copy(pathlib.Path(tmp, "main.pdf"), DIST / f"{NAME}.pdf")
    abstract = plain_abstract((PAPER / "main.tex").read_text(encoding="utf-8"))
    assert len(abstract) <= 1920, f"abstract has {len(abstract)} characters, arXiv takes 1920"
    (DIST / "abstract.txt").write_text(abstract + "\n", encoding="utf-8")
    sums = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in sorted(DIST.glob(f"{NAME}*")))
    (DIST / "SHA256SUMS").write_text(sums, encoding="utf-8")
    print(f"{src.name}: {len(FILES)} files; {NAME}.pdf: {pages} pages; warnings: {bad or 'none'}; abstract {len(abstract)} chars")
    print(sums, end="")


if __name__ == "__main__":
    main()
