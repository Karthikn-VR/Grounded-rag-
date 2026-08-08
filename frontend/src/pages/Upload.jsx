import { useRef, useState } from "react";
import { Link } from "react-router-dom";
import { uploadDocument } from "../api/documents";

const ACCEPT = ".pdf,.md,.markdown,.txt,.docx";

export default function Upload() {
  const [file, setFile] = useState(null);
  const [progress, setProgress] = useState(0);
  const [busy, setBusy] = useState(false);
  const [receipt, setReceipt] = useState(null);
  const [error, setError] = useState("");
  const inputRef = useRef(null);

  function onPick(event) {
    setFile(event.target.files?.[0] || null);
    setError("");
    setReceipt(null);
    setProgress(0);
  }

  async function handleUpload(event) {
    event.preventDefault();
    if (!file || busy) return;
    setError("");
    setBusy(true);
    setProgress(0);
    try {
      const result = await uploadDocument(file, (progressEvent) => {
        if (progressEvent.total) {
          setProgress(Math.round((progressEvent.loaded / progressEvent.total) * 100));
        }
      });
      setReceipt(result);
      setFile(null);
      if (inputRef.current) inputRef.current.value = "";
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="panel">
      <h1 className="panel-title">Upload</h1>
      <p className="panel-subtitle">
        Supported formats: PDF, Markdown, TXT, DOCX. Files are indexed in the
        background once accepted.
      </p>

      <form onSubmit={handleUpload} className="form">
        <input
          ref={inputRef}
          type="file"
          accept={ACCEPT}
          onChange={onPick}
          disabled={busy}
        />
        {file && (
          <p className="file-chip">
            {file.name} · {(file.size / 1024).toFixed(1)} KB
          </p>
        )}
        {busy && <progress className="progress" value={progress} max="100" />}
        {error && <div className="alert alert-error">{error}</div>}
        <button type="submit" className="btn btn-primary" disabled={!file || busy}>
          {busy ? "Uploading…" : "Upload"}
        </button>
      </form>

      {receipt && (
        <div className="alert alert-success">
          <strong>{receipt.filename}</strong> accepted for indexing
          (document {receipt.document_id}, {receipt.size_bytes} bytes).{" "}
          <Link to="/documents">View documents →</Link>
        </div>
      )}
    </section>
  );
}
