"""Проверки корпуса, нарезки и инструментов без вызова модели."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rag.chunks import chunk_file, chunks_covering
from rag.htmlmd import html_to_markdown
from rag.index import CorpusIndex
from rag.ingest import resolve_inside_docs
from rag.schema import GroundedAnswer, validate_answer
from rag.tools import grep_corpus, list_dir, read_file

_HTML = """
<div id="docContent">
  <div class="sect1" id="INDEXES-INTRO">
    <div class="titlepage"><h2 class="title">11.1. Introduction <a class="id_link" href="#INDEXES-INTRO">#</a></h2></div>
    <p>Suppose we have a table similar to this:</p>
    <pre class="programlisting">CREATE INDEX test1_id_index ON test1 (id);</pre>
  </div>
</div>
"""


class ConvertTests(unittest.TestCase):
    def test_keeps_sql_and_drops_permalink(self) -> None:
        markdown = html_to_markdown(_HTML)
        self.assertIn("CREATE INDEX test1_id_index ON test1 (id);", markdown)
        self.assertIn("<!-- section: INDEXES-INTRO -->", markdown)
        self.assertNotIn("](#", markdown)


class ChunkTests(unittest.TestCase):
    def test_line_range_matches_file_and_reverse_map(self) -> None:
        text = "Источник: https://www.postgresql.org/docs/17/indexes-intro.html\n\n# Введение\n<!-- section: INDEXES-INTRO -->\n\n" + ("Строка индекса.\n" * 80)
        chunks = chunk_file("indexes/introduction.md", text, "structure")
        self.assertTrue(chunks)
        lines = text.splitlines()
        for chunk in chunks:
            sliced = "\n".join(lines[chunk.start_line - 1 : chunk.end_line]).strip()
            self.assertEqual(sliced, chunk.text)
            self.assertTrue(chunk.url.startswith("https://www.postgresql.org/docs/17/"))
        covered = chunks_covering(chunks, "indexes/introduction.md", chunks[0].start_line, chunks[0].end_line)
        self.assertIn(chunks[0].id, covered)


class IndexTests(unittest.TestCase):
    def test_vector_and_fulltext_find_the_expected_page(self) -> None:
        documents = {
            "indexes/index-types.md": "# Типы\n\nПо умолчанию PostgreSQL создает B-tree.\n",
            "indexes/partial-indexes.md": "# Частичные\n\nПредикат WHERE уменьшает индекс.\n",
            "indexes/unique-indexes.md": "# Уникальные\n\nПовтор значения запрещен.\n",
        }
        chunks = []
        for path, text in documents.items():
            chunks.extend(chunk_file(path, text, "structure"))
        embeddings = np.eye(len(chunks), dtype=np.float32)
        index = CorpusIndex("structure", chunks, embeddings)
        vector_hit = index.vector_search(np.array([1, 0, 0], dtype=np.float32), 1)[0]
        self.assertEqual(vector_hit.chunk.path, "indexes/index-types.md")
        text_hit = index.fulltext_search("WHERE предикат", 1)[0]
        self.assertEqual(text_hit.chunk.path, "indexes/partial-indexes.md")


class ToolTests(unittest.TestCase):
    def test_files_stay_inside_the_corpus(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            docs = Path(folder)
            (docs / "indexes").mkdir()
            (docs / "indexes" / "unique-indexes.md").write_text("# Уникальные\n\nUNIQUE не дает повторов.\n", encoding="utf-8")
            with patch("rag.ingest.DOCS_ROOT", docs):
                with self.assertRaises(ValueError):
                    resolve_inside_docs("../secrets.txt")
                listing = list_dir("indexes")
                self.assertTrue(listing["ok"])
                self.assertIn("unique-indexes.md", listing["summary"])
                missing = read_file(_empty_index(), "indexes/missing.md")
                self.assertFalse(missing["ok"])
                found = grep_corpus(_empty_index(), "UNIQUE", "indexes")
                self.assertTrue(found["ok"])
                self.assertIn("unique-indexes.md", found["summary"])
                broken = grep_corpus(_empty_index(), "(", None)
                self.assertFalse(broken["ok"])
                self.assertIn("шаблон", broken["summary"].lower())


class SchemaTests(unittest.TestCase):
    def test_rejects_unknown_source_and_empty_citation(self) -> None:
        unknown = GroundedAnswer(answer="B-tree", source_ids=["missing"], status="answered")
        self.assertIsNotNone(validate_answer(unknown, {"index-types-s001"}))
        empty = GroundedAnswer(answer="B-tree", source_ids=[], status="answered")
        self.assertIsNotNone(validate_answer(empty, {"index-types-s001"}))
        ok = GroundedAnswer(answer="B-tree", source_ids=["index-types-s001"], status="answered")
        self.assertIsNone(validate_answer(ok, {"index-types-s001"}))


def _empty_index() -> CorpusIndex:
    chunk = chunk_file("indexes/unique-indexes.md", "# Уникальные\n\nUNIQUE не дает повторов.\n", "structure")[0]
    vector = np.zeros((1, 4), dtype=np.float32)
    return CorpusIndex("structure", [chunk], vector)


if __name__ == "__main__":
    unittest.main()
