/** Render the sources cited by an answer as a compact reference list. */
export default function Citations({ citations }) {
  return (
    <div className="citations">
      <p className="citations-title">Sources</p>
      <ol className="citations-list">
        {citations.map((citation) => (
          <li key={citation.index} className="citation">
            <span className="citation-marker">[{citation.index}]</span>{" "}
            <span className="citation-source">{formatSource(citation)}</span>
            <p className="citation-snippet">“{citation.snippet}”</p>
          </li>
        ))}
      </ol>
    </div>
  );
}

function formatSource(citation) {
  const bits = [];
  if (citation.source_name) bits.push(citation.source_name);
  if (citation.page) bits.push(`p. ${citation.page}`);
  if (citation.section) bits.push(`§ ${citation.section}`);
  return bits.join(" · ") || citation.document_id;
}
