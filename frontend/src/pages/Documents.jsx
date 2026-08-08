import { useCallback, useEffect, useState } from "react";
import { deleteDocument, listDocuments } from "../api/documents";

export default function Documents() {
  const [documents, setDocuments] = useState([]);
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState("");
  const [deleting, setDeleting] = useState(null);

  const refresh = useCallback(async () => {
    setBusy(true);
    setError("");
    try {
      const items = await listDocuments();
      setDocuments(items);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  async function handleDelete(documentId) {
    if (!window.confirm("Delete this document and all its chunks?")) return;
    setDeleting(documentId);
    setError("");
    try {
      await deleteDocument(documentId);
      await refresh();
    } catch (err) {
      setError(err.message);
    } finally {
      setDeleting(null);
    }
  }

  return (
    <section className="panel">
      <div className="panel-head">
        <h1 className="panel-title">Documents</h1>
        <button type="button" className="btn btn-secondary" onClick={refresh} disabled={busy}>
          Refresh
        </button>
      </div>

      {error && <div className="alert alert-error">{error}</div>}
      {busy ? (
        <p className="muted">Loading…</p>
      ) : documents.length === 0 ? (
        <p className="muted">
          No documents indexed yet.{" "}
          <a href="/upload">Upload one →</a>
        </p>
      ) : (
        <table className="table">
          <thead>
            <tr>
              <th>Source</th>
              <th>Chunks</th>
              <th>Pages</th>
              <th>Document ID</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {documents.map((doc) => (
              <tr key={doc.document_id}>
                <td>{doc.source_name}</td>
                <td>{doc.chunk_count}</td>
                <td>{doc.page_count}</td>
                <td className="mono">{doc.document_id}</td>
                <td className="table-actions">
                  <button
                    type="button"
                    className="btn btn-danger btn-sm"
                    onClick={() => handleDelete(doc.document_id)}
                    disabled={deleting === doc.document_id}
                  >
                    {deleting === doc.document_id ? "Deleting…" : "Delete"}
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}
