"use client";
import { useEffect, useState } from "react";

export type Theme = "light" | "dark";

export function applyTheme(t: Theme, animate = true) {
  const el = document.documentElement;
  if (animate) {
    el.classList.add("tt-anim");
    window.setTimeout(() => el.classList.remove("tt-anim"), 450);
  }
  el.dataset.theme = t;
}

export default function ThemeToggle() {
  const [theme, setTheme] = useState<Theme | null>(null);
  useEffect(() => {
    const read = () => setTheme(document.documentElement.dataset.theme === "light" ? "light" : "dark");
    read();
    const mq = matchMedia("(prefers-color-scheme: light)");
    const onSys = () => {
      let stored: string | null = null;
      try { stored = localStorage.getItem("theme"); } catch { /* private mode */ }
      if (stored !== "light" && stored !== "dark") { applyTheme(mq.matches ? "light" : "dark"); read(); }
    };
    mq.addEventListener("change", onSys);
    return () => mq.removeEventListener("change", onSys);
  }, []);
  const flip = () => {
    const next: Theme = theme === "light" ? "dark" : "light";
    applyTheme(next); setTheme(next);
    try { localStorage.setItem("theme", next); } catch { /* ignore */ }
  };
  return (
    <button type="button" className="iconbtn tt" onClick={flip} aria-pressed={theme === "light"}
      aria-label="Light theme" title={theme === "light" ? "Switch to dark theme" : "Switch to light theme"}>
      <svg className="sun" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" aria-hidden="true">
        <circle cx="12" cy="12" r="4.2" /><path d="M12 2.5v2.4M12 19.1v2.4M2.5 12h2.4M19.1 12h2.4M5.3 5.3 7 7M17 17l1.7 1.7M5.3 18.7 7 17M17 7l1.7-1.7" /></svg>
      <svg className="moon" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
        <path d="M20.5 14.2A8.5 8.5 0 0 1 9.8 3.5a8.5 8.5 0 1 0 10.7 10.7z" /></svg>
    </button>
  );
}
