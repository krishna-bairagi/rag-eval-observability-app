import type {
  BenchmarkResponse,
  CorpusResponse,
  CorpusUploadRequest,
  CorpusUploadResponse,
  EvaluateRequest,
  EvaluateResponse,
  HealthResponse,
  SearchRequest,
  SearchResponse,
} from "./types";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    ...init,
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errData = (await res.json()) as { detail?: string | Array<{ msg?: string }> };
      if (typeof errData.detail === "string") {
        detail = errData.detail;
      } else if (Array.isArray(errData.detail) && errData.detail[0]?.msg) {
        detail = errData.detail[0].msg;
      }
    } catch {
      // keep default HTTP status message
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/api/health");
}

export function fetchCorpus(): Promise<CorpusResponse> {
  return requestJson<CorpusResponse>("/api/corpus");
}

export function runSearch(payload: SearchRequest): Promise<SearchResponse> {
  return requestJson<SearchResponse>("/api/search", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function runEvaluate(payload: EvaluateRequest): Promise<EvaluateResponse> {
  return requestJson<EvaluateResponse>("/api/evaluate", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function runBenchmark(alpha: number, rrf_k: number): Promise<BenchmarkResponse> {
  return requestJson<BenchmarkResponse>("/api/benchmark", {
    method: "POST",
    body: JSON.stringify({ alpha, rrf_k }),
  });
}

export function uploadDocument(payload: CorpusUploadRequest): Promise<CorpusUploadResponse> {
  return requestJson<CorpusUploadResponse>("/api/corpus/upload", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}
