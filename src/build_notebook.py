"""Assemble the report notebook from the text parts and the core library sections."""
import re, sys
from pathlib import Path
import nbformat as nbf

SRC = Path(__file__).parent
core = (SRC / "rps1_core.py").read_text()
sections = {}
for m in re.finditer(r"^# %% \[section:(\w+)\]\n(.*?)(?=^# %% \[section:|\Z)", core, flags=re.S | re.M):
    sections[m.group(1)] = m.group(2).strip("\n")

cells = []
for part in sorted(SRC.glob("nb_p*.txt")):
    text = part.read_text()
    chunks = re.split(r"^<<(md|code|include:\w+)>>[ \t]*\n", text, flags=re.M)
    # chunks: [pre, tag1, body1, tag2, body2, ...]
    for tag, body in zip(chunks[1::2], chunks[2::2]):
        body = body.strip("\n")
        if tag == "md":
            cells.append(nbf.v4.new_markdown_cell(body))
        elif tag == "code":
            cells.append(nbf.v4.new_code_cell(body))
        else:
            name = tag.split(":", 1)[1]
            cells.append(nbf.v4.new_code_cell(sections[name]))
            if body:
                cells.append(nbf.v4.new_markdown_cell(body))

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
out = Path(sys.argv[1]) if len(sys.argv) > 1 else SRC.parent / "RPS1_Project_Report.ipynb"
nbf.write(nb, out)
print(f"wrote {out} with {len(cells)} cells ({sum(c.cell_type=='code' for c in cells)} code)")
