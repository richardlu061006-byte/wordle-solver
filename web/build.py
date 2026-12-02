"""Embed the word lists into web/template.html → docs/index.html (served by GitHub Pages)."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent.parent
html = (root / "web/template.html").read_text()
for key, name in [("ANSWERS", "answers.txt"), ("OTHERS", "other_words.txt")]:
    words = (root / "data" / name).read_text().split()
    html = html.replace(f"/*{key}*/[]", json.dumps(words, separators=(",", ":")))
(root / "docs").mkdir(exist_ok=True)
(root / "docs/index.html").write_text(html)
print("wrote docs/index.html", len(html) // 1024, "KB")
