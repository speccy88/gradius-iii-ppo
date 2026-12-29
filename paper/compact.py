"""Compact the PDF and compare text, destinations and rendered pages."""

from pathlib import Path
import pymupdf as pdf

RACINE = Path(__file__).resolve().parent


def liens(page):
    def coord(point):
        return tuple(round(v, 3) for v in point) if point is not None else None

    return [
        (
            a.get("kind"),
            a.get("uri"),
            a.get("nameddest"),
            a.get("page"),
            coord(a.get("to")),
            coord(a["from"]),
        )
        for a in page.get_links()
    ]


def comparer(source, copie):
    if len(source) != len(copie) or source.get_toc() != copie.get_toc():
        raise ValueError("Pagination or bookmarks changed.")
    for cle in ("title", "author", "subject"):
        if source.metadata[cle] != copie.metadata[cle]:
            raise ValueError(f"Changed metadata field {cle}")
    for n, (original, optimise) in enumerate(zip(source, copie, strict=True), 1):
        if original.get_text() != optimise.get_text():
            raise ValueError(f"Text differs on page {n}.")
        if liens(original) != liens(optimise):
            raise ValueError(f"Annotation differs on page {n}.")
        a = original.get_pixmap(dpi=115, alpha=False)
        b = optimise.get_pixmap(dpi=115, alpha=False)
        if (a.width, a.height, a.samples_mv) != (b.width, b.height, b.samples_mv):
            raise ValueError(f"Rendering differs on page {n}.")


def main():
    cible = RACINE / "report.pdf"
    candidat = RACINE / "report-controle.pdf"
    with pdf.open(RACINE / "main.pdf") as source:
        # Keep the TeX PDF identifier fixed for this release date.
        source.save(
            candidat,
            garbage=4,
            deflate=True,
            use_objstms=1,
            no_new_id=True,
            reproducible=True,
        )
        with pdf.open(candidat) as copie:
            comparer(source, copie)
        print(f"Compact copy matches all {len(source)} pages at 115 dpi.")
    candidat.replace(cible)


if __name__ == "__main__":
    main()
