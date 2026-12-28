"use client";
import { useEffect, useRef, useState } from "react";
import Player from "@/components/Player";
import { getJSON, postAnalyze, type DemoPhoto, type Health, type Payload } from "@/lib/api";
import { GRADE_COLORS } from "@/lib/dataset";

export default function Try() {
  const [health, setHealth] = useState<Health | null>(null);
  const [apiDown, setApiDown] = useState(false);
  const [file, setFile] = useState<File | null>(null);
  const [synthetic, setSynthetic] = useState(false);
  const [scenario, setScenario] = useState("B");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [payload, setPayload] = useState<Payload | null>(null);
  const [over, setOver] = useState(false);
  const [runId, setRunId] = useState(0);
  const [advanced, setAdvanced] = useState(false);
  const [demos, setDemos] = useState<DemoPhoto[]>([]);
  const [loadingDemo, setLoadingDemo] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const abort = useRef<AbortController | null>(null);

  useEffect(() => {
    getJSON<Health>("/api/health").then((h) => {
      setHealth(h);
      if (h.demoPhotos > 0) getJSON<DemoPhoto[]>("/api/demo-photos").then(setDemos).catch(() => setDemos([]));
    }).catch(() => setApiDown(true));
  }, []);

  const pick = (f: File | null) => { setFile(f); setSynthetic(false); setPayload(null); setError(null); };
  const loadDemo = async (d: DemoPhoto) => {
    setLoadingDemo(d.file); setError(null);
    try {
      const r = await fetch(d.url);
      if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
      pick(new File([await r.blob()], d.file, { type: "image/jpeg" }));
    } catch (e) { setError((e as Error).message); } finally { setLoadingDemo(null); }
  };
  const run = async (useSample = false) => {
    setBusy(true); setError(null); setPayload(null);
    const ac = new AbortController(); abort.current = ac;
    try {
      const p = await postAnalyze(useSample ? null : file, scenario, ac.signal);
      setPayload(p); setRunId((r) => r + 1);
    } catch (e) { if ((e as Error).name !== "AbortError") setError((e as Error).message); } finally { setBusy(false); }
  };
  const cancelRun = () => { abort.current?.abort(); setBusy(false); setPayload(null); setError(null); };

  return (
    <div className="wrap page">
      <h1>Try it on a retina photo</h1>
      <p className="lead">Upload a colour fundus photo, press Run, and watch each step of the analysis.</p>
      {apiDown && <div className="err"><b>The analysis service is not running.</b><br />Start it with <span className="mono">app/.venv/bin/uvicorn app.api:app --port 8000</span>, then reload this page.</div>}
      {health?.demo && (
        <div className="demo-flag"><b>Demo mode.</b> No trained model is loaded on this machine. The photo check, crop and tile grid are real.
          The scores are scripted placeholders, always stamped <b>Sample output</b> (or <b>Demo preview</b> for the known demo photos).</div>)}
      {health && !health.demo && <p className="demo-note">Predictions come from the trained tiled-MIL model running on this computer.</p>}
      {health?.demo && demos.length > 0 && (
        <p className="demo-note">Demo photos in <span className="mono">demo_photos/</span> return scripted results for team walkthroughs.</p>)}
      <label className={`drop ${over ? "over" : ""}`} onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
        onDrop={(e) => { e.preventDefault(); setOver(false); pick(e.dataTransfer.files?.[0] ?? null); }}>
        <b>{file ? file.name : "Drop a retina photo here"}</b>
        <span>{file ? `${(file.size / 1024).toFixed(0)} KB, ready to run` : "or click to browse. JPG, PNG or TIFF, up to 25 MB. The photo is not saved."}</span>
        <input ref={input} type="file" accept="image/jpeg,image/png,image/tiff" onChange={(e) => pick(e.target.files?.[0] ?? null)} />
      </label>
      <div className="picker">
        <button className="btn primary" disabled={!file || busy || apiDown} onClick={() => run(false)}>{busy ? "Preparing..." : "Run analysis"}</button>
        {busy && <button type="button" className="btn stopbtn" onClick={cancelRun}>Cancel</button>}
        {health?.demo && <button className="btn" disabled={busy || apiDown} onClick={() => { setFile(null); setSynthetic(true); run(true); }}>Use a sample retina</button>}
      </div>
      {health?.demo && (
        <div className="adv">
          <button type="button" className="adv-toggle" aria-expanded={advanced} aria-controls="adv-panel" onClick={() => setAdvanced((v) => !v)}>
            <svg width="12" height="12" viewBox="0 0 12 12" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M3 4.5 6 7.5 9 4.5" /></svg>
            Advanced
          </button>
          {advanced && (
            <div id="adv-panel" className="adv-panel">
              <select value={scenario} onChange={(e) => setScenario(e.target.value)} aria-label="Placeholder scores to show">
                {health.scenarios.map((s) => <option key={s.key} value={s.key}>Placeholder scores, sample {s.key}: {s.title}</option>)}
              </select>
              <p className="small">Only used for photos that are not in <span className="mono">demo_photos/</span>.</p>
            </div>)}
        </div>)}
      {demos.length > 0 && (
        <details className="demostrip">
          <summary>Demo photos <span>{demos.length} known photos, click one to load it</span></summary>
          <div className="dgroups">
            {[0, 1, 2, 3, 4].map((g) => (
              <div key={g} className="dgroup" style={{ ["--c" as string]: GRADE_COLORS[g] }}>
                <b><i />{g === 0 ? "No DR" : `Stage ${g}`}</b>
                <div className="dthumbs">
                  {demos.filter((d) => d.grade === g).map((d) => (
                    <button key={d.file} type="button" className={`dthumb ${file?.name === d.file ? "on" : ""}`} onClick={() => loadDemo(d)} disabled={busy || loadingDemo !== null}
                      aria-label={`Load demo photo ${d.id}, stage ${g}`} title={`${d.id} (stage ${g})`}>
                      <img src={d.thumb} alt="" loading="lazy" />
                      {loadingDemo === d.file && <em>Loading</em>}
                    </button>))}
                </div>
              </div>))}
          </div>
          <p className="small">Loading a photo here is the same as uploading it. Press Run analysis to start. {health?.demo ? "Results for these photos are scripted and stamped as a demo preview." : "The trained model reads them like any other upload."}</p>
        </details>)}
      {error && <div className="err"><b>The analysis could not run.</b><br />{error}</div>}
      {payload && <Player key={runId} D={payload} onCancel={cancelRun} />}
    </div>
  );
}
