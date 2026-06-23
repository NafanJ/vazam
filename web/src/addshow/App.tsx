import { useEffect, useRef, useState } from "react";
import { call } from "../shared/api";
import { initial } from "../shared/format";
import type {
  AniListSearchResult,
  AniListShowPreview,
  ShowImportResult,
} from "../shared/types";

export default function App() {
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<AniListSearchResult[]>([]);
  const [searching, setSearching] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [openId, setOpenId] = useState<number | null>(null);

  // Debounced, server-driven AniList search. A monotonically increasing token
  // discards responses that arrive out of order (the user kept typing).
  const tokenRef = useRef(0);
  useEffect(() => {
    const q = query.trim();
    if (!q) {
      setResults([]);
      setSearching(false);
      setError(null);
      return;
    }
    setSearching(true);
    const token = ++tokenRef.current;
    const t = setTimeout(async () => {
      try {
        const data = (await (await call("/shows/anilist/search?q=" + encodeURIComponent(q))).json()) as AniListSearchResult[];
        if (token !== tokenRef.current) return;
        setResults(data);
        setError(null);
      } catch (e) {
        if (token !== tokenRef.current) return;
        setError(`Search failed (${(e as Error).message}).`);
        setResults([]);
      } finally {
        if (token === tokenRef.current) setSearching(false);
      }
    }, 300);
    return () => clearTimeout(t);
  }, [query]);

  // Esc closes the preview.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpenId(null);
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, []);

  return (
    <div className="wrap">
      <div className="top">
        <a className="back" href="/">
          ‹ Dashboard
        </a>
        <a className="back" href="/characters">
          Characters
        </a>
      </div>
      <div style={{ marginTop: 12 }}>
        <div className="ttl">Add a show</div>
        <div className="count">Search AniList, preview the cast, then import it.</div>
      </div>

      <div className="search">
        <span className="ic">⌕</span>
        <input
          placeholder="show title…"
          autoComplete="off"
          autoFocus
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
      </div>

      {error && <div className="err">{error}</div>}

      <div className="list">
        {results.map((r) => (
          <button key={r.anilist_id} className="row" onClick={() => setOpenId(r.anilist_id)}>
            <div className="av">
              {r.image_url ? <img src={r.image_url} alt="" /> : initial(r.title)}
            </div>
            <div className="info">
              <div className="nm">{r.title}</div>
              <div className="sub">{r.year || "—"}</div>
            </div>
          </button>
        ))}
      </div>

      {!searching && query.trim() && results.length === 0 && !error && (
        <div className="empty">No shows found.</div>
      )}
      {searching && <div className="more">Searching…</div>}
      {!query.trim() && (
        <div className="hint">
          Imports the show plus its full cast (Japanese voice actors) as metadata.
          Add voice clips per character afterwards from the Characters page.
        </div>
      )}

      {openId != null && <PreviewModal anilistId={openId} onClose={() => setOpenId(null)} />}
    </div>
  );
}

function PreviewModal({ anilistId, onClose }: { anilistId: number; onClose: () => void }) {
  const [preview, setPreview] = useState<AniListShowPreview | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [importing, setImporting] = useState(false);
  const [importErr, setImportErr] = useState<string | null>(null);
  const [done, setDone] = useState<ShowImportResult | null>(null);

  useEffect(() => {
    (async () => {
      try {
        const data = (await (await call("/shows/anilist/" + anilistId)).json()) as AniListShowPreview;
        setPreview(data);
      } catch (e) {
        setLoadError(`Could not load preview (${(e as Error).message}).`);
      }
    })();
  }, [anilistId]);

  const doImport = async () => {
    setImporting(true);
    setImportErr(null);
    try {
      const res = (await (
        await call("/shows/import", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ anilist_id: anilistId, lang: "JAPANESE" }),
        })
      ).json()) as ShowImportResult;
      setDone(res);
    } catch (e) {
      setImportErr(`Import failed (${(e as Error).message}).`);
    } finally {
      setImporting(false);
    }
  };

  return (
    <div
      className="overlay show"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="modal">
        <div className="m-art">
          {preview?.image_url ? <img src={preview.image_url} alt="" /> : <div className="mono">?</div>}
          <div className="scrim" />
          <button className="close" onClick={onClose}>
            ✕
          </button>
        </div>
        <div className="m-body">
          {loadError ? (
            <div className="err">{loadError}</div>
          ) : !preview ? (
            <div className="more">Loading…</div>
          ) : (
            <>
              <div className="m-name">{preview.title}</div>
              <div className="m-sub">{preview.year || "—"}</div>
              {preview.description && <div className="synopsis">{preview.description}</div>}

              <div className="cast-ttl">Cast · {preview.characters.length} characters</div>
              <div className="cast-grid">
                {preview.characters.map((c, i) => (
                  <div className="cast" key={i}>
                    <div className="cav">
                      {c.image_url ? <img src={c.image_url} alt="" /> : initial(c.name)}
                    </div>
                    <div className="cmeta">
                      <div className="cnm">{c.name}</div>
                      <div className="cva">{c.actor_name || "—"}</div>
                    </div>
                  </div>
                ))}
              </div>

              {done ? (
                <>
                  <button className="save done" disabled>
                    ✓ Added {done.characters_added} characters
                  </button>
                  <div className="done-links">
                    <a href="/characters">View characters</a>
                    <a href="/">Identify</a>
                  </div>
                </>
              ) : (
                <button className="save" onClick={doImport} disabled={importing}>
                  {importing ? "Importing…" : "Add show + full cast"}
                </button>
              )}
              {importErr && <div className="err">{importErr}</div>}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
