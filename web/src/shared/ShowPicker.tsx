import { useEffect, useMemo, useState } from "react";
import "./showpicker.css";

export interface ShowOption {
  value: string; // "" is reserved for the "all" choice
  label: string;
  count?: number;
}

/**
 * A pill button that opens a searchable bottom sheet of tappable show pills.
 * `value` is "" for the all-shows choice; `onChange` reports the picked value.
 * Generic over what the value means (show id on Identify, show title on the
 * Characters page).
 */
export function ShowPicker({
  options,
  value,
  onChange,
  allLabel = "All shows",
}: {
  options: ShowOption[];
  value: string;
  onChange: (v: string) => void;
  allLabel?: string;
}) {
  const [open, setOpen] = useState(false);
  const [q, setQ] = useState("");

  const current = options.find((o) => o.value === value);
  const buttonLabel = current ? current.label : allLabel;

  const filtered = useMemo(() => {
    const s = q.trim().toLowerCase();
    if (!s) return options;
    return options.filter((o) => o.label.toLowerCase().includes(s));
  }, [options, q]);

  // Esc closes the sheet.
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [open]);

  const pick = (v: string) => {
    onChange(v);
    setOpen(false);
    setQ("");
  };

  return (
    <>
      <button type="button" className="showpick-btn" onClick={() => setOpen(true)}>
        <span className="spb-label">{buttonLabel}</span>
        <span className="spb-caret">▾</span>
      </button>

      {open && (
        <div
          className="sp-overlay"
          onClick={(e) => {
            if (e.target === e.currentTarget) setOpen(false);
          }}
        >
          <div className="sp-sheet">
            <div className="sp-head">
              <div className="sp-title">Filter by show</div>
              <button className="sp-close" onClick={() => setOpen(false)}>
                ✕
              </button>
            </div>
            <div className="sp-search">
              <span className="ic">⌕</span>
              <input
                autoFocus
                placeholder="search shows…"
                autoComplete="off"
                value={q}
                onChange={(e) => setQ(e.target.value)}
              />
            </div>
            <div className="sp-pills">
              <button className={`sp-pill${value === "" ? " on" : ""}`} onClick={() => pick("")}>
                {allLabel}
              </button>
              {filtered.map((o) => (
                <button
                  key={o.value}
                  className={`sp-pill${value === o.value ? " on" : ""}`}
                  onClick={() => pick(o.value)}
                >
                  {o.label}
                  {o.count != null ? ` (${o.count})` : ""}
                </button>
              ))}
              {filtered.length === 0 && <div className="sp-empty">No shows match “{q}”.</div>}
            </div>
          </div>
        </div>
      )}
    </>
  );
}
