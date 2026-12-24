"use client";
import { useEffect } from "react";

export type LightItem = {
  src: string; markedSrc?: string; title: string; grade: number; color: string; chips: { label: string; color?: string }[]; source: string; note?: string;
};

export default function Lightbox({ items, index, marked, onMarked, onIndex, onClose }: {
  items: LightItem[]; index: number; marked: boolean; onMarked: (v: boolean) => void; onIndex: (i: number) => void; onClose: () => void;
}) {
  const it = items[index];
  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
      if (e.key === "ArrowRight") onIndex(Math.min(items.length - 1, index + 1));
      if (e.key === "ArrowLeft") onIndex(Math.max(0, index - 1));
    };
    addEventListener("keydown", k);
    document.body.style.overflow = "hidden";
    return () => { removeEventListener("keydown", k); document.body.style.overflow = ""; };
  }, [index, items.length, onClose, onIndex]);
  if (!it) return null;
  const src = marked && it.markedSrc ? it.markedSrc : it.src;
  return (
    <div className="lb" role="dialog" aria-modal="true" aria-label={it.title} onClick={onClose}>
      <div className="lb-card" onClick={(e) => e.stopPropagation()}>
        <div className="lb-img"><img src={src} alt={it.title} /></div>
        <div className="lb-side">
          <button className="lb-x" onClick={onClose} aria-label="Close">&times;</button>
          <div className="lb-stage" style={{ ["--c" as string]: it.color }}>Stage {it.grade}</div>
          <h3>{it.title}</h3>
          <div className="lb-chips">{it.chips.length ? it.chips.map((c) => (
            <span key={c.label} className="dchip"><i style={{ background: c.color || "var(--amber)" }} />{c.label}</span>)) : <span className="small">No lesion labels</span>}</div>
          {it.markedSrc && (
            <label className="switch"><input type="checkbox" checked={marked} onChange={(e) => onMarked(e.target.checked)} /> Show lesion marking</label>)}
          <p className="small">{it.source}</p>
          {it.note && <p className="small">{it.note}</p>}
          <div className="lb-nav">
            <button onClick={() => onIndex(Math.max(0, index - 1))} disabled={index === 0}>Previous</button>
            <span className="mono small">{index + 1} / {items.length}</span>
            <button onClick={() => onIndex(Math.min(items.length - 1, index + 1))} disabled={index === items.length - 1}>Next</button>
          </div>
        </div>
      </div>
    </div>
  );
}
