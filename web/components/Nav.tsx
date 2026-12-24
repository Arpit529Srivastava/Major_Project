"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { AnimatePresence, LayoutGroup, motion } from "framer-motion";
import ThemeToggle from "@/components/ThemeToggle";
import type { Health } from "@/lib/api";

const LOGO = (
  <svg width="30" height="30" viewBox="0 0 40 40" aria-hidden="true">
    <defs><radialGradient id="lg" cx="42%" cy="40%" r="62%"><stop offset="0" stopColor="#F7C46B" /><stop offset=".55" stopColor="#D9733A" /><stop offset="1" stopColor="#8E2F14" /></radialGradient></defs>
    <circle cx="20" cy="20" r="18" fill="url(#lg)" />
    <path d="M24 17 C20 13 15 12 9 14 M24 17 C22 22 18 27 12 29 M24 17 C28 14 31 10 33 8 M24 17 C28 21 31 25 31 31" stroke="#5A170C" strokeWidth="1.3" strokeLinecap="round" fill="none" opacity=".75" />
    <circle cx="24" cy="17" r="3.6" fill="#FBE7B8" />
  </svg>
);

const LINKS: [string, string][] = [["/", "Home"], ["/try", "Try it"], ["/dataset", "Dataset"], ["/research", "For researchers"]];

export default function Nav() {
  const path = usePathname();
  const [demo, setDemo] = useState<boolean | null | undefined>(undefined);
  const [scrolled, setScrolled] = useState(false);
  const [open, setOpen] = useState(false);
  const [notice, setNotice] = useState(true);

  useEffect(() => {
    fetch("/api/health").then((r) => r.json()).then((h: Health) => setDemo(h.demo)).catch(() => setDemo(null));
    try { if (sessionStorage.getItem("notice-off") === "1") setNotice(false); } catch { /* ignore */ }
    const on = () => setScrolled(window.scrollY > 6);
    on(); addEventListener("scroll", on, { passive: true });
    return () => removeEventListener("scroll", on);
  }, []);
  useEffect(() => { setOpen(false); }, [path]);
  useEffect(() => {
    if (!open) return;
    const k = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    addEventListener("keydown", k); return () => removeEventListener("keydown", k);
  }, [open]);

  const status = demo === undefined ? null : demo === null
    ? { cls: "off", text: "API offline", tip: "The API is not reachable, so Try it and the results pages cannot load data. Start it with the uvicorn command in the README." }
    : demo ? { cls: "", text: "demo mode", tip: "Demo mode: no trained checkpoint is loaded, so scores are scripted and stamped SAMPLE OUTPUT." }
      : { cls: "live", text: "live model", tip: "A trained checkpoint is loaded and scores come from the model." };
  const chip = status && <span className={`status ${status.cls}`} title={status.tip}><i />{status.text}</span>;

  return (
    <>
      {notice && (
        <div className="notice" role="note">
          <div className="wrap">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M12 3 2.5 20h19z" /><path d="M12 10v5M12 17.6v.1" /></svg>
            <span><b>Research prototype.</b> Not a medical device and not for clinical use.</span>
            <button type="button" aria-label="Dismiss notice" onClick={() => { setNotice(false); try { sessionStorage.setItem("notice-off", "1"); } catch { /* ignore */ } }}>&times;</button>
          </div>
        </div>
      )}
      <header className={`nav ${scrolled || open ? "scrolled" : ""}`}>
        <div className="wrap">
          <div className="brandwrap">
            <Link href="/" className="brand" aria-label="Early-stage DR detection, home">{LOGO}<span>Early-stage DR<span className="long"> detection</span></span></Link>
            {chip}
          </div>
          <nav className="links" aria-label="Main">
            <LayoutGroup id="nav">
              {LINKS.map(([href, label]) => {
                const on = path === href;
                return (
                  <Link key={href} href={href} className={on ? "on" : ""} aria-current={on ? "page" : undefined}>
                    {on && <motion.span layoutId="pillbg" className="pillbg" transition={{ type: "spring", stiffness: 420, damping: 34 }} />}
                    <span>{label}</span>
                  </Link>);
              })}
            </LayoutGroup>
          </nav>
          <div className="actions">
            <ThemeToggle />
            <Link href="/try" className="btn primary sm">Upload a photo</Link>
            <button type="button" className="iconbtn burger" aria-label="Menu" aria-expanded={open} aria-controls="mpanel" onClick={() => setOpen((v) => !v)}>
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" aria-hidden="true">
                <path d="M4 7h16" style={{ transformBox: "fill-box", transformOrigin: "center", transition: "transform .25s ease", transform: open ? "translateY(5px) rotate(45deg)" : "none" }} />
                <path d="M4 12h16" style={{ transition: "opacity .2s ease", opacity: open ? 0 : 1 }} />
                <path d="M4 17h16" style={{ transformBox: "fill-box", transformOrigin: "center", transition: "transform .25s ease", transform: open ? "translateY(-5px) rotate(-45deg)" : "none" }} />
              </svg>
            </button>
          </div>
        </div>
        <AnimatePresence>
          {open && (
            <motion.div id="mpanel" className="mpanel" initial={{ opacity: 0, y: -10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -10 }} transition={{ duration: 0.22 }}>
              {LINKS.map(([href, label]) => (
                <Link key={href} href={href} className={`ml ${path === href ? "on" : ""}`} aria-current={path === href ? "page" : undefined}>{label}</Link>))}
              <div className="mrow">{chip}<Link href="/try" className="btn primary sm">Upload a photo</Link></div>
            </motion.div>)}
        </AnimatePresence>
      </header>
    </>
  );
}
