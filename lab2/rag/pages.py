"""Страницы документации PostgreSQL 17, из которых собирается корпус."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Page:
    filename: str
    relative: str
    url: str


PAGES: tuple[Page, ...] = (
    Page("indexes-intro.html", "indexes/introduction.md", "https://www.postgresql.org/docs/17/indexes-intro.html"),
    Page("indexes-types.html", "indexes/index-types.md", "https://www.postgresql.org/docs/17/indexes-types.html"),
    Page("indexes-multicolumn.html", "indexes/multicolumn-indexes.md", "https://www.postgresql.org/docs/17/indexes-multicolumn.html"),
    Page("indexes-ordering.html", "indexes/indexes-and-order-by.md", "https://www.postgresql.org/docs/17/indexes-ordering.html"),
    Page("indexes-bitmap-scans.html", "indexes/combining-indexes.md", "https://www.postgresql.org/docs/17/indexes-bitmap-scans.html"),
    Page("indexes-unique.html", "indexes/unique-indexes.md", "https://www.postgresql.org/docs/17/indexes-unique.html"),
    Page("indexes-expressional.html", "indexes/indexes-on-expressions.md", "https://www.postgresql.org/docs/17/indexes-expressional.html"),
    Page("indexes-partial.html", "indexes/partial-indexes.md", "https://www.postgresql.org/docs/17/indexes-partial.html"),
    Page("indexes-index-only-scans.html", "indexes/index-only-scans.md", "https://www.postgresql.org/docs/17/indexes-index-only-scans.html"),
    Page("indexes-opclass.html", "indexes/operator-classes.md", "https://www.postgresql.org/docs/17/indexes-opclass.html"),
    Page("indexes-collations.html", "indexes/indexes-and-collations.md", "https://www.postgresql.org/docs/17/indexes-collations.html"),
    Page("indexes-examine.html", "indexes/examining-index-usage.md", "https://www.postgresql.org/docs/17/indexes-examine.html"),
    Page("using-explain.html", "query-plans/using-explain.md", "https://www.postgresql.org/docs/17/using-explain.html"),
)
