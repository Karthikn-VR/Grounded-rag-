import client from "./client";

/** Upload a file for background indexing. */
export async function uploadDocument(file, onUploadProgress) {
  const form = new FormData();
  form.append("file", file);
  const { data } = await client.post("/documents", form, {
    headers: { "Content-Type": "multipart/form-data" },
    onUploadProgress,
  });
  return data;
}

/** List indexed documents. @returns {Promise<Array<{document_id, source_name, chunk_count, page_count}>>} */
export async function listDocuments() {
  const { data } = await client.get("/documents");
  return data;
}

/** Delete a document (and its chunks) by id. */
export async function deleteDocument(documentId) {
  await client.delete(`/documents/${documentId}`);
}
