"""Read both manuscript formats from the same three source files."""
from pathlib import Path
import re

BASE = Path(__file__).resolve().parent

def source(filename):
    return (BASE / filename).read_text("utf-8-sig").strip()

def blocks(filename):
    """Separate paragraphs and explicit page breaks. Keep table rows together."""
    return [s.strip() for s in re.split(r"\n(?:[ \t]*\n)+", source(filename)) if s.strip()]

def table_rows(s):
    rows = [[v.strip() for v in line.strip().strip("|").split("|")]
            for line in s.splitlines()]
    assert len(rows) > 2 and all(len(row)==len(rows[0]) for row in rows), s
    assert all(re.fullmatch(r":?-+:?",v) for v in rows[1]), rows[1]
    return rows[:1] + rows[2:]

def column_proportions(rows):
    """Allocate extra room for text, preserving the original table geometry."""
    cols = len(rows[0])
    if cols == 3:
        return [139/476,149/476,188/476]
    if cols == 6 and rows[0][0] == "Study and model":
        return [v/476 for v in (166,57,57,57,50,89)]
    # Give wide labels more room without squeezing short numeric cells.
    weights=[max(7, min(44,max(map(len,c))))**0.7 for c in zip(*rows)]
    return [v/sum(weights) for v in weights]

texts=[]
breaks=[]
formulas=[]
for filename in ("paper.md","appendix.md","supplement.md"):
    if filename=="appendix.md":
        main_end=len(texts)
    if filename=="supplement.md":
        supp_start=len(texts)
    page_start = bool(texts)
    for paragraph in blocks(filename):
        if paragraph=="---":
            page_start=True
            continue
        if page_start or paragraph=="## References":
            breaks.append(len(texts))
        page_start=False
        if paragraph.startswith("$$"):
            assert filename=="appendix.md" and paragraph.endswith("$$"), paragraph
            formula=" ".join(paragraph[2:-2].strip().splitlines())
            assert formula
            formulas.append(formula)
            k=len(formulas)
            paragraph=f"![Equation A{k}. {formula}](equations/eq_{k:02d}.png)"
        texts.append(paragraph)

equations=len(formulas)
labels=[]
for i,t in enumerate(texts):
    if t.startswith("**Figure "):
        label=re.match(r"\*\*Figure (S?\d+)\.",t)
        assert label, t
        key=label.group(1)
        assert texts[i-1].startswith("![") and texts[i-1].endswith(f"](figures/figure_{key}.png)"), (key,texts[i-1])
        assert (i>=supp_start)==key.startswith("S"), key
        labels.append(key)
    if t.startswith("|"):
        table_rows(t)
    if t.startswith("**Table "):
        assert texts[i+1].startswith("|"), t
n_main=sum(not k.startswith("S") for k in labels)
n_supp=len(labels)-n_main
expected=[str(i+1) for i in range(n_main)]+[f"S{i+1}" for i in range(n_supp)]
assert labels==expected, (labels,expected)
assert sum(s.startswith("![") for s in texts)==len(labels)+equations
assert sum(t.startswith("**Table ") for t in texts)==sum(t.startswith("|") for t in texts)
assert texts[0].startswith("# ") and "## References" in texts[:main_end]
links=set(re.findall(r"\]\(((?:https?://|mailto:)[^)]+)\)","\n".join(texts)))
