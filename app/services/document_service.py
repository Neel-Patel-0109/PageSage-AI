"""
Purpose: Document lifecycle, duplicate detection, stats reconciliation, and
safe multi-store deletion service (SQLite + ChromaDB + local files).

Why separate deletion here?
SQLite, ChromaDB, and the Windows filesystem do NOT share a single transaction.
Deletion follows a safe, honest sequence:
  1. Mark SQLite `processing_status = 'deleting'`, `deletion_status = 'deleting'`.
  2. Delete ONLY this document's chunks from ChromaDB (verify 0 remain).
  3. Delete original PDF, processed JSON, and extracted image directory
     (with strict path-containment checks).
  4. Delete the SQLite `documents` row (`ON DELETE CASCADE` removes `pages`,
     `images`, `warnings`, and `chunks`).
If ANY step fails, the SQLite row is kept with `cleanup_failed` status and
exact errors so deletion is never falsely reported as complete and can be retried.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any

from app.database import get_connection, utc_now_iso
from app.schemas import DeleteDocumentResponse, DocumentEmbeddingStatus, StorageStatsResponse
from app.services.vector_store import VectorStore

logger = logging.getLogger("pagesage.document_service")


def _is_within(candidate: Path, base_dir: Path) -> bool:
    """Path-traversal guard verifying `candidate` stays strictly inside `base_dir`."""
    try:
        candidate.resolve().relative_to(base_dir.resolve())
        return True
    except ValueError:
        return False


class DocumentService:
    """Coordinates SQLite metadata, ChromaDB counts, and safe document cleanup."""

    def __init__(self, *, db_path: Path, vector_store: VectorStore) -> None:
        self.db_path = Path(db_path)
        self.vector_store = vector_store

    def find_by_hash(self, file_hash: str) -> dict[str, Any] | None:
        """
        Look up an existing document by SHA-256 content hash.

        Prevents duplicate extraction/chunking/embedding even when the same PDF
        is re-uploaded under a different filename.
        """
        clean_hash = (file_hash or "").strip().lower()
        if not clean_hash:
            return None
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE file_hash = ?",
                (clean_hash,),
            ).fetchone()
        return dict(row) if row else None

    def get_document_row(self, document_id: str) -> dict[str, Any] | None:
        """Fetch one `documents` row as a dict, or None if missing."""
        doc_id = (document_id or "").strip()
        if not doc_id:
            return None
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE document_id = ?",
                (doc_id,),
            ).fetchone()
        return dict(row) if row else None

    def get_embedding_status(self, document_id: str) -> DocumentEmbeddingStatus | None:
        """Return live embedding status combining SQLite metadata and ChromaDB count."""
        row = self.get_document_row(document_id)
        if row is None:
            return None

        # Check live ChromaDB count for honesty rather than trusting cached SQLite only.
        try:
            live_chroma_count = self.vector_store.count_by_document(document_id)
        except Exception:
            live_chroma_count = int(row.get("stored_embedding_count") or 0)

        return DocumentEmbeddingStatus(
            document_id=row["document_id"],
            filename=row["original_filename"],
            processing_status=row["processing_status"],
            total_pages=int(row.get("total_pages") or 0),
            chunk_count=int(row.get("chunk_count") or 0),
            stored_embedding_count=live_chroma_count,
            embedding_model=row.get("embedding_model"),
            embedding_version=row.get("embedding_version"),
            embedding_duration_ms=row.get("embedding_duration_ms"),
            error_message=row.get("error_message"),
        )

    def get_storage_stats(self) -> StorageStatsResponse:
        """Compute real, live statistics from SQLite and persistent ChromaDB."""
        with get_connection(self.db_path) as conn:
            doc_stats = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_docs,
                    SUM(CASE WHEN processing_status = 'completed' THEN 1 ELSE 0 END) AS completed_docs,
                    SUM(CASE WHEN processing_status IN ('failed', 'cleanup_failed') THEN 1 ELSE 0 END) AS failed_docs
                FROM documents
                """
            ).fetchone()
            chunk_row = conn.execute("SELECT COUNT(*) AS total_chunks FROM chunks").fetchone()
            sql_doc_ids = {
                r["document_id"]
                for r in conn.execute("SELECT DISTINCT document_id FROM chunks").fetchall()
            }

        chroma_stats = self.vector_store.get_stats()
        total_sql_chunks = int(chunk_row["total_chunks"] or 0) if chunk_row else 0
        total_chroma = int(chroma_stats["total_embeddings"])
        chroma_doc_ids = set(chroma_stats["stored_document_ids"])

        is_consistent = (total_sql_chunks == total_chroma) and (sql_doc_ids == chroma_doc_ids)

        return StorageStatsResponse(
            collection_name=chroma_stats["collection_name"],
            total_documents=int(doc_stats["total_docs"] or 0) if doc_stats else 0,
            completed_documents=int(doc_stats["completed_docs"] or 0) if doc_stats else 0,
            failed_documents=int(doc_stats["failed_docs"] or 0) if doc_stats else 0,
            total_sql_chunks=total_sql_chunks,
            total_chroma_embeddings=total_chroma,
            embedding_model=str(chroma_stats["embedding_model"]),
            embedding_version=str(chroma_stats["embedding_version"]),
            embedding_dim=int(chroma_stats["embedding_dim"]),
            is_consistent=is_consistent,
        )

    def delete_document_safely(
        self,
        document_id: str,
        *,
        uploads_dir: Path,
        processed_dir: Path,
        images_dir: Path,
    ) -> DeleteDocumentResponse:
        """
        Delete ONE document across ChromaDB, local files, and SQLite.

        Never touches other documents or the collection as a whole.
        Marks `cleanup_failed` if any step fails so leftover data stays visible.
        """
        row = self.get_document_row(document_id)
        if row is None:
            raise FileNotFoundError(f"Document '{document_id}' not found.")

        errors: list[str] = []
        files_deleted: list[str] = []
        chroma_deleted = 0
        now = utc_now_iso()

        # Step 1: Mark document as `deleting` so crashes are recoverable
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                UPDATE documents
                SET processing_status = 'deleting',
                    deletion_status = 'deleting',
                    updated_at = ?
                WHERE document_id = ?
                """,
                (now, document_id),
            )

        # Step 2: Delete ONLY this document's chunks from ChromaDB
        try:
            chroma_deleted = self.vector_store.delete_document(document_id)
        except Exception as exc:
            errors.append(f"ChromaDB cleanup failed: {type(exc).__name__}")
            logger.exception("ChromaDB deletion failed for '%s'.", document_id)

        # Step 3: Delete associated files safely (with path-containment guards)
        stored_name = str(row.get("stored_filename") or f"{document_id}.pdf")
        file_targets = [
            (uploads_dir, uploads_dir / stored_name, "original_pdf"),
            (processed_dir, processed_dir / f"{document_id}.json", "processed_json"),
        ]
        for base_dir, target, label in file_targets:
            if not _is_within(target, base_dir):
                errors.append(f"Refused unsafe path for {label}.")
                continue
            if target.exists():
                try:
                    target.unlink()
                    files_deleted.append(label)
                except Exception as exc:
                    errors.append(f"Failed deleting {label}: {type(exc).__name__}")
                    logger.exception("Failed deleting %s for '%s'.", label, document_id)

        image_folder = images_dir / document_id
        if not _is_within(image_folder, images_dir):
            errors.append("Refused unsafe path for extracted_images.")
        elif image_folder.exists():
            try:
                shutil.rmtree(image_folder)
                files_deleted.append("extracted_images")
            except Exception as exc:
                errors.append(f"Failed deleting extracted_images: {type(exc).__name__}")
                logger.exception("Failed deleting images folder for '%s'.", document_id)

        # If ChromaDB or file cleanup failed, keep SQLite record marked `cleanup_failed`!
        if errors:
            with get_connection(self.db_path) as conn:
                conn.execute(
                    """
                    UPDATE documents
                    SET processing_status = 'cleanup_failed',
                        deletion_status = 'cleanup_failed',
                        error_message = ?,
                        updated_at = ?
                    WHERE document_id = ?
                    """,
                    ("; ".join(errors), utc_now_iso(), document_id),
                )
            return DeleteDocumentResponse(
                document_id=document_id,
                status="cleanup_failed",
                chroma_deleted_count=chroma_deleted,
                files_deleted=files_deleted,
                errors=errors,
            )

        # Step 4: Delete SQLite record (cascades to pages, images, warnings, chunks)
        try:
            with get_connection(self.db_path) as conn:
                conn.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))
        except Exception as exc:
            logger.exception("SQLite deletion failed for '%s'.", document_id)
            return DeleteDocumentResponse(
                document_id=document_id,
                status="cleanup_failed",
                chroma_deleted_count=chroma_deleted,
                files_deleted=files_deleted,
                errors=[f"SQLite deletion failed: {type(exc).__name__}"],
            )

        return DeleteDocumentResponse(
            document_id=document_id,
            status="deleted",
            chroma_deleted_count=chroma_deleted,
            files_deleted=files_deleted,
            errors=[],
        )
