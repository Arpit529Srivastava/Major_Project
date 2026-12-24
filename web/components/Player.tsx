"use client";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { Payload } from "@/lib/api";

const LOOK = [
  "A shared ConvNeXt-Tiny encoder reads this tile at full detail.",
  "It searches for tiny red dots, small bleeds and yellow deposits.",
  "Each tile gets a score for how much it should count.",
  "Tiles that look more suspicious earn more attention.",
  "Nothing is averaged away: every kept tile is read on its own.",
  "The heatmap is being built from these attention scores.",
];
const STEPS = ["Check it is a retina photo", "Crop the black border", "Cut into tiles", "Look at each tile", "Combine the evidence", "Result"];

export default function Player({ D, onCancel }: { D: Payload; onCancel?: () => void }) {
  const [stopped, setStopped] = useState(false);
  const [step, setStep] = useState(0);
  const [failed, setFailed] = useState(false);
  const [checksShown, setChecksShown] = useState(0);
  const [cropPhase, setCropPhase] = useState<0 | 1 | 2 | 3>(0); // 0 none, 1 full box, 2 on retina, 3 done
  const [gridOn, setGridOn] = useState(false);
  const [keptShown, setKeptShown] = useState(0);
  const [lit, setLit] = useState(0);
  const [combine, setCombine] = useState(false);
  const [heatReady, setHeatReady] = useState(false);
  const [done, setDone] = useState(false);
  const [cap, setCap] = useState<[string, string]>(["", ""]);
  const [blend, setBlend] = useState(70);
  const [showGrid, setShowGrid] = useState(true);
  const [showScores, setShowScores] = useState(true);
  const run = useRef(0);
  const fast = useRef(false);
  const pend = useRef(new Set<() => void>());
  const [runKey, setRunKey] = useState(0);

  const n = D.tiles.length;
  const tag = D.kind === "demo" ? "Demo preview: " : D.sample ? "Sample: " : "";
  const mx = Math.max(...D.weights, 1e-9);
  const cell = n ? D.tiles[0].s * 100 : 25;
  const grid = Math.round(100 / cell);
  const keptSet = useMemo(() => new Set(D.tiles.map((t) => `${Math.round((t.x * 100) / cell)},${Math.round((t.y * 100) / cell)}`)), [D.tiles, cell]);
  const skipped = useMemo(() => {
    const o: { i: number; j: number }[] = [];
    for (let j = 0; j < grid; j++) for (let i = 0; i < grid; i++) if (!keptSet.has(`${i},${j}`)) o.push({ i, j });
    return o;
  }, [grid, keptSet]);
  const top3 = useMemo(() => D.weights.map((w, i) => [w, i]).sort((a, b) => b[0] - a[0]).slice(0, 3).map((x) => x[1]), [D.weights]);
  const fit = useMemo(() => {
    const a = D.origW / D.origH;
    return a >= 1 ? { x: 0, y: (100 - 100 / a) / 2, w: 100, h: 100 / a } : { x: (100 - 100 * a) / 2, y: 0, w: 100 * a, h: 100 };
  }, [D.origW, D.origH]);

  const sleep = (ms: number) => new Promise<void>((res) => {
    if (fast.current) return res();
    const t = setTimeout(() => { pend.current.delete(res); res(); }, ms);
    pend.current.add(() => { clearTimeout(t); res(); });
  });
  const flush = () => { pend.current.forEach((f) => f()); pend.current.clear(); };

  const play = useCallback(async () => {
    const my = ++run.current;
    const q = D.delay > 0 ? 0.5 : 1; // keep the non-tile steps brisk when the tile steps are stretched
    const chk = () => { if (my !== run.current) throw new Error("cancel"); };
    fast.current = matchMedia("(prefers-reduced-motion: reduce)").matches;
    setStopped(false); setStep(0); setFailed(false); setChecksShown(0); setCropPhase(0); setGridOn(false); setKeptShown(0); setLit(0);
    setCombine(false); setHeatReady(false); setDone(false);
    try {
      setCap(["Checking that this is a retina photo", "Looking for a round field of view, a dark border and the red-orange tone of a retina."]);
      await sleep(500 * q); chk();
      for (let k = 1; k <= D.checks.length; k++) { setChecksShown(k); await sleep(420 * q); chk(); }
      if (!D.valid) { setFailed(true); setCap(["This does not look like a retina photo", "Nothing was analysed."]); return; }
      await sleep(500 * q); chk();
      setStep(1); setCap(["Cropping the black border", "So every pixel the model reads is retina."]);
      setCropPhase(1); await sleep(300 * q); chk(); setCropPhase(2); await sleep(1600 * q); chk(); setCropPhase(3); await sleep(1000 * q); chk();
      setStep(2); setCap(["Cutting into tiles", "Up to 16 tiles of 384 px keep every microaneurysm at full detail. Mostly-black tiles are skipped."]);
      // Steps 3 and 4 share one time budget. Demo photos get D.delay seconds (about 25, so the whole run is about 30 s); everything else keeps the short default.
      const T = D.delay > 0 ? D.delay * 1000 : 0;
      setGridOn(true); await sleep(T ? 0.1 * T : 1000); chk();
      for (let k = 1; k <= n; k++) {
        setKeptShown(k);
        if (T) setCap(["Cutting into tiles", `Tile ${k} of ${n} placed. Each is 384 px, kept at full detail so tiny red dots survive.`]);
        await sleep(T ? (0.15 * T) / n : 90); chk();
      }
      setCap([`${n} tiles kept, ${skipped.length} skipped`, "The model reads each kept tile separately, at the photo's original sharpness."]); await sleep(T ? 0.05 * T : 1300); chk();
      setStep(3);
      for (let k = 0; k < n; k++) {
        setLit(k + 1);
        setCap([`${tag}Looking at tile ${k + 1} of ${n}`, `${T ? LOOK[Math.floor((k * LOOK.length) / n)] + " " : "A shared ConvNeXt-Tiny encoder reads this tile. "}Its attention score is ${(D.weights[k] * 100).toFixed(1)}%.`]);
        await sleep(T ? (0.7 * T) / n : 430); chk();
      }
      setStep(4); setCap([`${tag}Combining the evidence`, "Tiles with higher attention count for more. The weighted sum feeds the grade and lesion heads."]);
      setCombine(true); await sleep((1500 + n * 40) * q); chk();
      setHeatReady(true); await sleep((1600) * q); chk();
      setStep(6); setDone(true);
      setCap(["Results",
        D.kind === "demo" ? "Scripted from this photo's known label, not a model prediction." : D.sample ? "Placeholder numbers, not a prediction about this photo." : "Model output for this photo."]);
    } catch (e) { if ((e as Error).message !== "cancel") console.error(e); }
  }, [D, n, skipped.length]);

  useEffect(() => { play(); return () => { run.current++; flush(); }; }, [play, runKey]);

  const stop = () => {
    run.current++; flush();
    setStopped(true);
    setCap(["Stopped", "The analysis was stopped here and nothing more is running. Press Replay to start again, or Cancel to go back."]);
  };
  const cancel = () => { run.current++; flush(); onCancel?.(); };

  const top = D.grade.indexOf(Math.max(...D.grade));
  const progress = failed ? 0 : (Math.min(step, 6) / 6) * 100;
  const cb = (() => {
    if (cropPhase <= 1) return { l: fit.x, t: fit.y, w: fit.w, h: fit.h };
    const [a, b, c, d] = D.bbox;
    return { l: fit.x + a * fit.w, t: fit.y + b * fit.h, w: (c - a) * fit.w, h: (d - b) * fit.h };
  })();
  const heatOp = done ? (blend / 100) * 0.9 : heatReady ? 0.63 : 0;
  const litNow = done ? 0 : lit;

  return (
    <div className="player">
      <div className="prog" aria-hidden="true"><i style={{ width: `${progress}%` }} /></div>
      <div className="pgrid">
        <div>
          <div className="stage">
            <img className="orig fade" alt="Uploaded photo" src={D.orig} style={{ opacity: cropPhase >= 3 ? 0 : 1 }} />
            {D.valid && <div className="cropbox" style={{ left: `${cb.l}%`, top: `${cb.t}%`, width: `${cb.w}%`, height: `${cb.h}%`, opacity: cropPhase === 1 || cropPhase === 2 ? 1 : 0 }} />}
            {D.valid && <img className="fade" alt="Cropped retina" src={D.crop} style={{ opacity: cropPhase >= 3 ? 1 : 0 }} />}
            {D.valid && <img className="fade" alt="Attention heatmap" src={D.heat} style={{ opacity: heatOp }} />}
            {D.valid && (
              <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true" style={{ display: !showGrid && done ? "none" : undefined }}>
                {skipped.map(({ i, j }) => <rect key={`s${i}${j}`} x={i * cell} y={j * cell} width={cell} height={cell} className={`skip ${keptShown >= n && gridOn ? "on" : ""}`} />)}
                {[25, 50, 75].map((v, k) => (<g key={v}>
                  <path d={`M${v} 0V100`} className="gl" style={{ strokeDashoffset: gridOn ? 0 : 100, transitionDelay: `${k * 0.12}s` }} />
                  <path d={`M0 ${v}H100`} className="gl" style={{ strokeDashoffset: gridOn ? 0 : 100, transitionDelay: `${k * 0.12}s` }} /></g>))}
                {D.tiles.map((t, k) => {
                  const isLit = k < litNow || (done && false);
                  const kept = k < keptShown;
                  const op = k < lit && !heatReady ? 0.12 + 0.6 * (D.weights[k] / mx) : 0;
                  return <rect key={k} x={t.x * 100 + 0.15} y={t.y * 100 + 0.15} width={t.s * 100 - 0.3} height={t.s * 100 - 0.3}
                    className={`tile ${kept ? "kept" : ""} ${isLit ? "lit" : ""} ${done && top3.includes(k) ? "top" : ""}`}
                    style={{ fill: `rgba(242,176,74,${op})` }} />;
                })}
                {D.tiles.map((t, k) => {
                  const on = done ? top3.includes(k) && showScores : k < lit && !heatReady;
                  const cx = t.x * 100 + t.s * 50, cy = t.y * 100 + t.s * 50;
                  return <g key={`l${k}`} className={`lab ${on ? "on" : ""}`}><rect className="tlbg" x={cx - 6} y={cy - 2.6} width={12} height={5.2} rx={1.2} />
                    <text className="tl" x={cx} y={cy + 1.15}>{Math.round(D.weights[k] * 100)}%</text></g>;
                })}
              </svg>
            )}
          </div>
          {done && (
            <div className="tools">
              <label>Heatmap <input type="range" min={0} max={100} value={blend} onChange={(e) => setBlend(+e.target.value)} aria-label="Heatmap blend" /></label>
              <label><input type="checkbox" checked={showGrid} onChange={(e) => setShowGrid(e.target.checked)} /> Tile grid</label>
              <label><input type="checkbox" checked={showScores} onChange={(e) => setShowScores(e.target.checked)} /> Tile scores</label>
            </div>
          )}
        </div>
        <div>
          <ol className="steps">
            {STEPS.map((s, i) => (
              <li key={s} className={failed && i === 0 ? "fail" : i < step ? "done" : i === step && !failed ? "act" : ""}>
                <span className="n">{failed && i === 0 ? "!" : i < step ? "\u2713" : i + 1}</span><span>{s}</span>
              </li>))}
          </ol>
          <div className="cap" aria-live="polite">{cap[0]}<small>{cap[1]}</small></div>
          {(step === 0 || failed) && (
            <div className="checks">
              {D.checks.slice(0, checksShown).map((c) => (
                <div key={c.name} className={`ck ${c.status}`}><b>{{ pass: "OK", warn: "!", fail: "X" }[c.status]}</b><span>{c.name}</span><span>{c.detail}</span></div>))}
            </div>)}
          {failed && (
            <div className="errbox"><b>Rejected:</b> {D.reason}<br />Upload an unedited colour fundus photograph with the dark border still around it.
              This is a simple heuristic, so a genuine photo can occasionally be rejected.</div>)}
          {(step === 2 || step === 3) && !failed && lit > 0 && (
            <div className="tprog" role="progressbar" aria-valuemin={0} aria-valuemax={n} aria-valuenow={lit} aria-label="Tiles looked at">
              <div className="tprog-top"><b>Looking at tile {lit} of {n}</b><span className="mono">{Math.round((100 * lit) / n)}%</span></div>
              <div className="tprog-bar"><i style={{ width: `${(100 * lit) / n}%` }} /></div>
            </div>)}
          {step === 4 && combine && !done && (
            <div>
              <div className="seg">{D.weights.map((w, i) => <i key={i} style={{ flex: w, opacity: 0.35 + (0.65 * w) / mx }} />)}</div>
              <div className="heads" style={{ opacity: heatReady ? 1 : 0.3, transition: "opacity .6s" }}><span>Grade 0 to 4</span><span>7 lesion scores</span><span>Heatmap</span></div>
            </div>)}
          {done && (
            <div className="res">
              <div className="gtop"><span className="gnum" style={{ ["--c" as string]: D.colors[top] }}>{top}</span><span className="gname">{D.gradeNames[top]}</span>
                <span className="gp">{(D.grade[top] * 100).toFixed(1)}% of the grade probability</span></div>
              <div className="scale">{D.grade.map((p, i) => (
                <div key={i} className={`col ${i === top ? "top" : ""}`}><span className="pc">{Math.round(p * 100)}%</span>
                  <div className="bar" style={{ height: Math.max(4, p * 70), background: D.colors[i] }} /></div>))}</div>
              <div className="labels">{D.gradeShort.map((s, i) => <span key={s} className={i === top ? "top" : ""}>{s}</span>)}</div>
              <div className="chips">{D.lesions.map((nme, i) => <span key={nme} className={`lchip ${D.lesion[i] >= 0.5 ? "hit" : ""}`}>{nme}<em>{Math.round(D.lesion[i] * 100)}%</em></span>)}</div>
              <p className="small">Lesions in amber scored 50% or more. {D.kind === "demo" ? "Demo preview: this photo is a known demo photo, so its grade and lesions are scripted from its label. Nothing here was computed by a model. " : D.sample ? "Demo mode: no trained checkpoint is loaded, so every score here is scripted. " : ""}Research prototype, not a medical device and not for clinical use.</p>
            </div>)}
          <div className="ctl">
            {!done && !failed && !stopped && <button type="button" className="stop" onClick={stop}>Stop</button>}
            {!done && !failed && onCancel && <button type="button" className="cancel" onClick={cancel}>Cancel</button>}
            {(done || failed || stopped) && <button onClick={() => setRunKey((k) => k + 1)}>Replay</button>}
            {!done && !failed && D.kind !== "demo" && <button onClick={() => { fast.current = true; flush(); }}>Skip to result</button>}
          </div>
        </div>
      </div>
    </div>
  );
}
