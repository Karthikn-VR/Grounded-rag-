import { useEffect, useRef, useState } from "react";
import { chatStream } from "../api/chat";
import Citations from "../components/Citations";

const WELCOME = {
  role: "assistant",
  content:
    "Hello! Ask me anything about the documents you've indexed. I'll answer with sources.",
};

export default function Chat() {
  const [messages, setMessages] = useState([WELCOME]);
  const [sessionId, setSessionId] = useState(null);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  async function handleSubmit(event) {
    event.preventDefault();
    const query = input.trim();
    if (!query || busy) return;

    setError("");
    setInput("");
    setBusy(true);
    // An empty assistant message is the placeholder the stream fills in.
    setMessages((prev) => [
      ...prev,
      { role: "user", content: query },
      { role: "assistant", content: "", citations: [], pending: true },
    ]);

    try {
      const events = chatStream(query, { session_id: sessionId });
      for await (const event of events) {
        if (event.type === "session") {
          setSessionId(event.session_id);
        } else if (event.type === "delta") {
          setMessages((prev) => {
            const next = [...prev];
            const last = next[next.length - 1];
            next[next.length - 1] = {
              ...last,
              content: last.content + event.content,
            };
            return next;
          });
        } else if (event.type === "done") {
          setMessages((prev) => {
            const next = [...prev];
            next[next.length - 1] = {
              role: "assistant",
              content: event.answer,
              citations: event.citations || [],
              latency_ms: event.latency_ms,
              used_chunks: event.used_chunks,
              total_chunks: event.total_chunks,
              pending: false,
            };
            return next;
          });
        }
      }
    } catch (err) {
      setError(err.message);
      setMessages((prev) => {
        const next = [...prev];
        next[next.length - 1] = {
          role: "assistant",
          content: `⚠️ ${err.message}`,
          pending: false,
        };
        return next;
      });
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="chat">
      <div className="chat-log">
        {messages.map((message, index) => (
          <div key={index} className={`bubble ${message.role}`}>
            <div className="bubble-text">
              {message.content || (message.pending ? "…" : "")}
            </div>
            {message.citations?.length > 0 && (
              <Citations citations={message.citations} />
            )}
            {message.latency_ms != null && (
              <div className="bubble-meta">
                {Math.round(message.latency_ms)} ms · {message.used_chunks}/
                {message.total_chunks} chunks
              </div>
            )}
          </div>
        ))}
        <div ref={bottomRef} />
      </div>

      {error && <div className="alert alert-error">{error}</div>}

      <form onSubmit={handleSubmit} className="chat-composer">
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask a question about your documents…"
          disabled={busy}
          autoFocus
        />
        <button type="submit" className="btn btn-primary" disabled={busy || !input.trim()}>
          {busy ? "Thinking…" : "Send"}
        </button>
      </form>
    </section>
  );
}
