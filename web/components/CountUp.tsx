"use client";
import { useEffect, useRef, useState } from "react";

export default function CountUp({ value, decimals = 0 }: { value: number; decimals?: number }) {
  const ref = useRef<HTMLSpanElement>(null);
  const [v, setV] = useState(0);
  useEffect(() => {
    const el = ref.current!;
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) { setV(value); return; }
    let raf = 0, started = false;
    const run = () => {
      if (started) return; started = true;
      const t0 = performance.now(), dur = 1600;
      const f = (t: number) => { const p = Math.min(1, (t - t0) / dur); setV(value * (1 - Math.pow(1 - p, 3))); if (p < 1) raf = requestAnimationFrame(f); };
      raf = requestAnimationFrame(f);
    };
    const io = new IntersectionObserver((es) => { if (es.some((e) => e.isIntersecting)) run(); }, { threshold: 0.5 });
    io.observe(el);
    return () => { io.disconnect(); cancelAnimationFrame(raf); };
  }, [value]);
  return <span ref={ref}>{v.toFixed(decimals)}</span>;
}
