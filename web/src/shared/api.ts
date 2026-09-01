// Same-origin fetch helper. The FastAPI app serves these pages and the API,
// and HTTP Basic auth is handled transparently by the browser.

// Optional backend override kept for parity with the old characters page
// (read from localStorage "vazam_backend"); empty string ⇒ same origin.
export function apiBase(): string {
  try {
    return (JSON.parse(localStorage.getItem("vazam_backend") || '""') || "").replace(/\/$/, "");
  } catch {
    return "";
  }
}

// Carries the status and the parsed FastAPI `detail` so callers can act on a
// specific failure (the enrollment agreement guard returns 409 with a score)
// instead of only showing the message.
export class ApiError extends Error {
  status: number;
  detail: unknown;
  constructor(status: number, message: string, detail: unknown) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

export async function call(path: string, opts?: RequestInit): Promise<Response> {
  // Always advertise JSON so the content-negotiated GET /characters returns the
  // data list (a browser navigation to /characters sends Accept: text/html and
  // gets the admin page instead). Caller-supplied headers win.
  const headers = { Accept: "application/json", ...(opts?.headers || {}) };
  const r = await fetch(apiBase() + path, { ...opts, headers });
  if (!r.ok) {
    const text = await r.text().catch(() => "");
    let detail: unknown;
    try {
      detail = JSON.parse(text).detail;
    } catch {
      detail = undefined;
    }
    const message =
      detail && typeof detail === "object" && "message" in detail
        ? String((detail as { message: unknown }).message)
        : `${r.status} ${text.slice(0, 140)}`.trim();
    throw new ApiError(r.status, message, detail);
  }
  return r;
}
