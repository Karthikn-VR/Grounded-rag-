/**
 * Parse a fetch-based Server-Sent Events response and yield one parsed JSON
 * event per `data:` frame. Streaming responses cannot use EventSource because
 * the chat endpoint is a POST, so we read the body stream manually.
 */
export async function* streamSse(response) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let sep;
    while ((sep = buffer.indexOf("\n\n")) !== -1) {
      const frame = buffer.slice(0, sep);
      buffer = buffer.slice(sep + 2);
      for (const line of frame.split("\n")) {
        if (!line.startsWith("data: ")) continue;
        const raw = line.slice(6).trim();
        if (!raw) continue;
        try {
          yield JSON.parse(raw);
        } catch {
          // A malformed frame should not kill the stream — skip it.
        }
      }
    }
  }
}
