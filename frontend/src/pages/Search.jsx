import { useState } from "react";
import { search } from "../api/search";

export default function Search() {
  const [query, setQuery] = useState("");
  const [topK, setTopK] = useState(5);
  const [results, setResults] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function handleSubmit(event) {
    event.preventDefault();
    if (!query.trim() || busy) return;
    setError("");
    setBusy(true);
    try {
      const response = await search(query, { top_k: topK });
      setResults(response.results);
    } catch (err) {
      setError(err.message);
      setResults(null);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="panel">
      <h1 className="panel-title">Search</h1>
      <form onSubmit={handleSubmit} className="form form-row">
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Search the index…"
          disabled={busy}
          autoFocus
        />
        <label className="field field-inline">
          <span>Top K</span>
          <input
            type="number"
            min="1"
            max="20"
            value={topK}
            onChange={(e) => setTopK(Number(e.target.value))}
            className="input-number"
          />
        </label>
        <button type="submit" className="btn btn-primary" disabled={busy || !query.trim()}>
          {busy ? "Searching…" : "Search"}
        </button>
      </form>

      {error && <div className="alert alert-error">{error}</div>}

      {results && (
        <>
          <p className="result-count">
            {results.length === 0 ? "No results." : `${results.length} result${results.length === 1 ? "" : "s"}:`}
          </p>
          <ol className="results">
            {results.map((result, index) => (
              <li key={result.id || index} className="result">
                <div className="result-head">
                  <span className="result-rank">#{index + 1}</span>
                  <span className="result-score">score {result.score.toFixed(4)}</span>
                  <span className="result-source">{formatSource(result.metadata)}</span>
                </div>
                <p className="result-text">{result.text}</p>
              </li>
            ))}
          </ol>
        </>
      )}
    </section>
  );
}

function formatSource(metadata) {
  const bits = [];
  if (metadata?.source_name) bits.push(metadata.source_name);
  if (metadata?.page) bits.push(`p. ${metadata.page}`);
  if (metadata?.section) bits.push(`§ ${metadata.section}`);
  return bits.join(" · ") || "unknown source";
}
