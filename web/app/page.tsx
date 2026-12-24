"use client";
import Link from "next/link";
import { useEffect, useState } from "react";
import RetinaGlobe from "@/components/RetinaGlobe";
import Reveal from "@/components/Reveal";
import CountUp from "@/components/CountUp";
import { getJSON, type Results } from "@/lib/api";

const GLYPHS = [
  <svg key="a" viewBox="0 0 120 72"><rect x="6" y="5" width="108" height="62" rx="5" fill="#02050a" stroke="#24324A" /><circle cx="60" cy="36" r="27" fill="#B5532A" /><circle cx="72" cy="33" r="5" fill="#F4D9A0" /><path d="M72 33 52 24M72 33 48 40M72 33 56 52" stroke="#5a170c" strokeWidth="1.4" fill="none" /></svg>,
  <svg key="b" viewBox="0 0 120 72"><g transform="translate(28 4)"><rect width="64" height="64" fill="#02050a" /><circle cx="32" cy="32" r="29" fill="#B5532A" /><path d="M16 0V64M32 0V64M48 0V64M0 16H64M0 32H64M0 48H64" stroke="#DCE5F0" strokeOpacity=".7" strokeWidth="1" /><g fill="#02050a" opacity=".8"><rect width="16" height="16" /><rect x="48" width="16" height="16" /><rect y="48" width="16" height="16" /><rect x="48" y="48" width="16" height="16" /></g><rect x="32" y="16" width="16" height="16" fill="none" stroke="#F2B04A" strokeWidth="2" /></g></svg>,
  <svg key="c" viewBox="0 0 120 72"><g fill="#B5532A" stroke="var(--bone)" strokeOpacity=".6"><rect x="6" y="8" width="20" height="20" /><rect x="6" y="26" width="20" height="20" /><rect x="6" y="44" width="20" height="20" /></g><path d="M28 18H44M28 36H44M28 54H44" stroke="var(--faint)" /><rect x="44" y="6" width="38" height="60" rx="6" fill="var(--deck2)" stroke="var(--amber-b)" /><path d="M52 20H74M52 30H74M52 40H74M52 50H74" stroke="var(--amber-b)" strokeOpacity=".6" strokeWidth="3" strokeLinecap="round" /><path d="M84 18H100M84 36H100M84 54H100" stroke="var(--faint)" /><g fill="var(--amber-b)"><rect x="100" y="12" width="14" height="10" rx="2" /><rect x="100" y="31" width="14" height="10" rx="2" /><rect x="100" y="49" width="14" height="10" rx="2" /></g></svg>,
  <svg key="d" viewBox="0 0 120 72"><g><rect x="6" y="8" width="16" height="10" fill="#56B4E9" /><rect x="24" y="8" width="16" height="10" fill="#F0E442" /><rect x="42" y="8" width="16" height="10" fill="#E69F00" /><rect x="60" y="8" width="16" height="10" fill="#D55E00" /><rect x="78" y="8" width="16" height="10" fill="#CC79A7" /></g><g fill="var(--amber-b)"><circle cx="12" cy="40" r="4" /><circle cx="26" cy="40" r="4" /><circle cx="40" cy="40" r="4" /><circle cx="54" cy="40" r="4" opacity=".35" /><circle cx="68" cy="40" r="4" opacity=".35" /><circle cx="82" cy="40" r="4" opacity=".35" /><circle cx="96" cy="40" r="4" opacity=".35" /></g><g transform="translate(6 52)"><rect width="30" height="16" fill="#02050a" /><circle cx="15" cy="8" r="7" fill="#B5532A" /><circle cx="18" cy="8" r="4" fill="var(--amber-b)" opacity=".9" /></g></svg>,
];
const STEPS = [
  ["Upload", "A colour photo of the retina. The app first checks that it really is one."],
  ["Cut into tiles", "Up to 16 tiles, each kept at full detail so tiny red dots survive."],
  ["Read every tile", "One ConvNeXt-Tiny network scores each tile and learns how much it matters."],
  ["See the result", "A grade from 0 to 4, seven lesion scores and a heatmap of where it looked."],
];

export default function Home() {
  const [res, setRes] = useState<Results | null>(null);
  const [err, setErr] = useState(false);
  useEffect(() => { getJSON<Results>("/api/results").then(setRes).catch(() => setErr(true)); }, []);
  const mil = res?.models.mil.headline, base = res?.models.base.headline;
  return (
    <>
      <div className="wrap">
        <section className="hero">
          <div>
            <h1>Early-Stage Diabetic Retinopathy Detection</h1>
            <p className="lede">A deep-learning model that reads a retina photo tile by tile, and shows you where it looked.</p>
            <div className="cta">
              <Link href="/try" className="btn primary">Upload a retina photo</Link>
              <a href="#how" className="btn">How it works</a>
            </div>
          </div>
          <RetinaGlobe />
        </section>

        <section id="how" className="section band bandA">
          <Reveal><h2>How it works</h2><p className="sub">Four steps from photo to heatmap.</p></Reveal>
          <div className="how">
            {STEPS.map(([t, d], i) => (
              <Reveal key={t} delay={i * 0.1} className="step">
                {GLYPHS[i]}<div className="k">{i + 1}</div><h3>{t}</h3><p>{d}</p>
              </Reveal>
            ))}
          </div>
        </section>

        <section className="section band bandB">
          <Reveal><h2>What it achieves so far</h2><p className="sub">Tested once on held-out photos from the MMRDR dataset.</p></Reveal>
          {mil && base ? (
            <Reveal><div className="stats">
              <div className="stat"><div className="n"><CountUp value={100 * mil.accuracy} decimals={1} /><sup>%</sup></div>
                <p>of grades correct on {mil.n.toLocaleString()} unseen photos. The standard 224 px model gets {(100 * base.accuracy).toFixed(1)}%.</p></div>
              <div className="stat"><div className="n"><CountUp value={mil.qwk} decimals={3} /><sup>QWK</sup></div>
                <p>agreement with human graders, where 1.0 is perfect. Errors are mostly one grade off.</p></div>
              <div className="stat"><div className="n a"><CountUp value={100 * mil.g1_recall} decimals={1} /><sup>%</sup></div>
                <p>of mild (Grade 1) cases found, the stage that is easiest to miss.</p></div>
            </div>
            <p className="note">One training run. The standard model finds more mild cases ({(100 * base.g1_recall).toFixed(1)}%) but raises many more false alarms.
              The full, honest comparison is on the <Link href="/research" style={{ color: "var(--amber-t)", textDecoration: "underline", textUnderlineOffset: "3px" }}>For researchers</Link> page.</p></Reveal>
          ) : (
            <p className="note">{err ? "Start the API (uvicorn app.api:app --port 8000) to load the results." : "Loading results..."}</p>
          )}
        </section>

        <section className="final ctaband">
          <Reveal><h2>Try it on a retina photo</h2><p>Watch each step of the analysis happen, then see the heatmap.</p>
            <Link href="/try" className="btn primary">Upload a retina photo</Link></Reveal>
        </section>
      </div>
    </>
  );
}
