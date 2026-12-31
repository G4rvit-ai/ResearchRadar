const API_BASE = (import.meta.env.VITE_API_BASE || "").replace(/\/$/, "");

function queryString(params) {
  const search = new URLSearchParams();
  Object.entries(params).forEach(([key, value]) => {
    if (value !== undefined && value !== null && value !== "") {
      search.set(key, String(value));
    }
  });
  return search.toString();
}

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { Accept: "application/json", ...(options.headers || {}) },
    ...options,
  });
  let payload = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }
  if (!response.ok) {
    const detail =
      payload && typeof payload.detail === "string"
        ? payload.detail
        : Array.isArray(payload?.detail)
          ? payload.detail.map((item) => item.msg || "Invalid value").join("; ")
          : `Request failed with status ${response.status}.`;
    throw new Error(detail);
  }
  return payload;
}

export const api = {
  health: () => request("/api/health"),
  overview: () => request("/api/overview"),
  search: ({ q, topK, minScore, topicId, expand }) =>
    request(
      `/api/search?${queryString({
        q,
        top_k: topK,
        min_score: minScore,
        topic_id: topicId === "" || topicId === null ? undefined : topicId,
        expand: expand ? "true" : "false",
      })}`,
    ),
  recommendations: (rowIndex, topK = 5) =>
    request(`/api/papers/${rowIndex}/recommendations?${queryString({ top_k: topK })}`),
  rag: ({ q, topPapers, topSentences, maxPerPaper }) =>
    request(
      `/api/rag?${queryString({
        q,
        top_papers: topPapers,
        top_sentences: topSentences,
        max_per_paper: maxPerPaper,
      })}`,
    ),
  topic: (topicId) => request(`/api/topics/${topicId}`),
  keywords: (keyword, topK = 10) =>
    request(`/api/keywords?${queryString({ keyword, top_k: topK })}`),
};
