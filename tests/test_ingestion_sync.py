"""Unit tests for multi-format ingestion, incremental Qdrant sync, and citations."""

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from docx import Document as DocxDocument
from langchain_core.embeddings import Embeddings

from hr_assistant import chat_store, config, document_loader, pipeline, tools, vector_store


def _write_minimal_pdf(path: str, text: str) -> None:
    """Write a valid single-page PDF containing extractable text without extra deps."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
        f"4 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
        + stream
        + b"\nendstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    with open(path, "wb") as f:
        f.write(out)


class _CountingFakeEmbeddings(Embeddings):
    """Deterministic lightweight embeddings that count embed_documents calls."""

    def __init__(self):
        self.doc_calls = 0

    def _vec(self, text: str) -> list[float]:
        low = text.lower()
        return [
            1.0 if "parental" in low else 0.1,
            1.0 if "tuition" in low else 0.1,
            1.0 if "leave" in low else 0.1,
            float(len(text) % 10) / 10.0,
        ]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.doc_calls += 1
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class MultiFormatLoaderTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_loads_txt_md_docx_and_pdf_with_metadata(self):
        txt_path = os.path.join(self.tmpdir.name, "leave.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("Annual leave is 20 days.")

        md_path = os.path.join(self.tmpdir.name, "remote.md")
        with open(md_path, "w", encoding="utf-8") as f:
            f.write("# Remote Policy\nUp to 2 days WFH.")

        docx_path = os.path.join(self.tmpdir.name, "benefits.docx")
        doc = DocxDocument()
        doc.add_paragraph("Tuition reimbursement is up to $2000 per year.")
        doc.save(docx_path)

        pdf_path = os.path.join(self.tmpdir.name, "parental.pdf")
        _write_minimal_pdf(pdf_path, "Parental leave is 16 weeks paid.")

        txt_docs = document_loader.load_file(txt_path, base_dir=self.tmpdir.name)
        md_docs = document_loader.load_file(md_path, base_dir=self.tmpdir.name)
        docx_docs = document_loader.load_file(docx_path, base_dir=self.tmpdir.name)
        pdf_docs = document_loader.load_file(pdf_path, base_dir=self.tmpdir.name)

        self.assertEqual(txt_docs[0].metadata["source"], "leave.txt")
        self.assertEqual(md_docs[0].metadata["file_name"], "remote.md")
        self.assertIn("Tuition reimbursement", docx_docs[0].page_content)
        self.assertEqual(pdf_docs[0].metadata["page"], 1)
        self.assertIn("Parental leave", pdf_docs[0].page_content)


class IncrementalQdrantSyncTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.data_dir = os.path.join(self.tmpdir.name, "data")
        self.qdrant_dir = os.path.join(self.tmpdir.name, "qdrant")
        self.db_path = os.path.join(self.tmpdir.name, "kb.db")
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.qdrant_dir, exist_ok=True)
        vector_store._close_local_client()

    def tearDown(self):
        vector_store._close_local_client()
        self.tmpdir.cleanup()

    def test_incremental_add_skip_update_and_delete(self):
        leave_path = os.path.join(self.data_dir, "leave.txt")
        with open(leave_path, "w", encoding="utf-8") as f:
            f.write("Employees receive 20 annual leave days.")

        tuition_path = os.path.join(self.data_dir, "tuition.md")
        with open(tuition_path, "w", encoding="utf-8") as f:
            f.write("Tuition assistance covers up to 2000 dollars.")

        fake_embed = _CountingFakeEmbeddings()
        with (
            patch.object(config, "DATA_DIR", self.data_dir),
            patch.object(config, "QDRANT_PATH", self.qdrant_dir),
            patch.object(config, "CHAT_DB_PATH", self.db_path),
            patch.object(config, "QDRANT_COLLECTION_NAME", "test_kb"),
        ):
            # 1. Initial sync indexes both files
            s1 = vector_store.sync_knowledge_base(
                data_dir=self.data_dir, db_path=self.db_path, embeddings_model=fake_embed
            )
            self.assertEqual(sorted(s1["added"]), ["leave.txt", "tuition.md"])
            calls_after_s1 = fake_embed.doc_calls
            self.assertGreaterEqual(calls_after_s1, 2)

            # 2. Re-sync without changes skips all embedding calls
            s2 = vector_store.sync_knowledge_base(
                data_dir=self.data_dir, db_path=self.db_path, embeddings_model=fake_embed
            )
            self.assertEqual(s2["added"], [])
            self.assertEqual(sorted(s2["unchanged"]), ["leave.txt", "tuition.md"])
            self.assertEqual(fake_embed.doc_calls, calls_after_s1)

            # 3. Modify one file -> only modified file is re-embedded
            with open(tuition_path, "w", encoding="utf-8") as f:
                f.write("Tuition assistance covers up to 3500 dollars.")
            s3 = vector_store.sync_knowledge_base(
                data_dir=self.data_dir, db_path=self.db_path, embeddings_model=fake_embed
            )
            self.assertEqual(s3["updated"], ["tuition.md"])
            self.assertEqual(s3["unchanged"], ["leave.txt"])
            self.assertGreater(fake_embed.doc_calls, calls_after_s1)

            vs = vector_store.load_vector_store(embeddings_model=fake_embed)
            results = vs.similarity_search("tuition", k=3)
            tuition_texts = [d.page_content for d in results if d.metadata.get("source") == "tuition.md"]
            self.assertTrue(any("3500" in t for t in tuition_texts))
            self.assertFalse(any("2000" in t for t in tuition_texts))

            # 4. Delete file -> removed from Qdrant and manifest
            os.remove(tuition_path)
            s4 = vector_store.sync_knowledge_base(
                data_dir=self.data_dir, db_path=self.db_path, embeddings_model=fake_embed
            )
            self.assertEqual(s4["deleted"], ["tuition.md"])
            manifest = chat_store.get_knowledge_manifest(db_path=self.db_path)
            self.assertEqual(list(manifest.keys()), ["leave.txt"])


class CitationCaptureTests(unittest.TestCase):
    def test_ask_with_sources_captures_and_clears_on_block(self):
        fake_retriever = MagicMock()
        fake_retriever.invoke.return_value = [
            SimpleNamespace(
                page_content="Parental leave is 16 weeks.",
                metadata={"source": "uploads/parental.pdf", "file_name": "parental.pdf", "page": 2},
            ),
            SimpleNamespace(
                page_content="Additional parental detail.",
                metadata={"source": "uploads/parental.pdf", "file_name": "parental.pdf", "page": 2},
            ),
        ]
        search_tool = tools.create_search_tool(fake_retriever)

        def fake_agent_invoke(_payload):
            search_tool.invoke({"question": "parental leave"})
            return {"messages": [SimpleNamespace(content="Parental leave is 16 weeks (parental.pdf).")]}

        mock_agent = MagicMock()
        mock_agent.invoke.side_effect = fake_agent_invoke

        with (
            patch.object(pipeline, "check_input", return_value=(True, "ok")),
            patch.object(pipeline, "check_output", return_value=(True, "ok")),
        ):
            answer, citations = pipeline.ask_with_sources(mock_agent, "How long is parental leave?")

        self.assertIn("16 weeks", answer)
        self.assertEqual(len(citations), 1)
        self.assertEqual(citations[0]["file_name"], "parental.pdf")
        self.assertEqual(citations[0]["page"], 2)


if __name__ == "__main__":
    unittest.main()
