"""Optional, lossless cleanup of duplicate PDF objects. Run after Tectonic."""
from pathlib import Path
import pymupdf as fitz

root = Path(__file__).resolve().parent
original = fitz.open(root / "main.pdf")
target = root / "report.pdf"
original.save(target, garbage=4, deflate=True, use_objstms=1)
result = fitz.open(target)
assert len(result) == len(original)
assert result.get_toc() == original.get_toc()
for source, copy in zip(original, result, strict=True):
    assert source.get_text() == copy.get_text()
    assert len(source.get_links()) == len(copy.get_links())
    assert source.get_pixmap().digest == copy.get_pixmap().digest
print("Verified the optimized report", len(result), "pages")
