"use client";
import { useEffect, useState } from "react";
import { getJSON, type Model, type Results } from "@/lib/api";

const PERI = "var(--peri)", TEAL = "var(--teal)";

function Compare({ r }: { r: Results }) {
  const m = r.models.mil.headline, b = r.models.base.headline;
  const rows: [string, string, keyof typeof m][] = [
    ["Accuracy", "share of photos given the right grade", "accuracy"],
    ["Macro-F1", "average over the five grades", "macro_f1"],
    ["QWK", "agreement with graders; far-off mistakes cost more", "qwk"],
    ["Grade 1 recall", "mild cases found (the headline metric)", "g1_recall"],
    ["Grade 1 precision", "of photos called mild, how many really are", "g1_precision"],
    ["Microaneurysm AUC", "ranking quality for the lesion that defines Grade 1", "ma_auc"],
  ];
  const cmB = r.models.base.confusion, cmM = r.models.mil.confusion;
  const h0 = cmM[0].reduce((a, c) => a + c, 0), n1 = cmM[1].reduce((a, c) => a + c, 0);
  const hist = r.models.mil.history.map((h) => h.val_g1_recall);
  return (
    <>
      <div className="legend"><span><i style={{ background: PERI }} />{r.models.base.label}</span><span><i style={{ background: TEAL }} />{r.models.mil.label}</span>
        <span style={{ marginLeft: "auto" }}>delta = tiled MIL minus baseline</span></div>
      {rows.map(([nm, sub, k]) => {
        const bv = b[k] as number, mv = m[k] as number, d = mv - bv;
        return (
          <div className="cmp" key={nm}>
            <div className="nm">{nm}<small>{sub}</small></div>
            <div>
              <div className={`brow ${bv > mv ? "best" : ""}`}><div className="track"><i style={{ width: `${100 * bv}%`, background: PERI }} /></div><span className="v">{bv.toFixed(3)}</span></div>
              <div className={`brow ${mv > bv ? "best" : ""}`}><div className="track"><i style={{ width: `${100 * mv}%`, background: TEAL }} /></div><span className="v">{mv.toFixed(3)}</span></div>
            </div>
            <div className={`delta ${d > 0 ? "up" : "down"}`}>{d > 0 ? "+" : ""}{d.toFixed(3)}</div>
          </div>);
      })}
      <div className="callout"><b>Read this before quoting Grade 1 recall.</b> The baseline finds more mild cases ({b.g1_recall.toFixed(3)} against {m.g1_recall.toFixed(3)}), so on that metric alone it wins.
        It gets there partly by calling healthy eyes mild: {cmB[0][1]} of the {h0.toLocaleString()} healthy test photos ({((100 * cmB[0][1]) / h0).toFixed(1)}%), against {cmM[0][1]} ({((100 * cmM[0][1]) / h0).toFixed(1)}%) for tiled MIL.
        Its Grade 1 precision is {b.g1_precision.toFixed(3)}, so fewer than a third of its mild calls are right. Tiled MIL wins on accuracy, macro-F1, QWK and Grade 1 precision.
        Mild recall is also a noisy target: there are only {n1} mild test photos (one photo moves it {(100 / n1).toFixed(2)} points) and tiled MIL&apos;s validation Grade 1 recall swung between {Math.min(...hist).toFixed(2)} and {Math.max(...hist).toFixed(2)} from epoch to epoch. One training run per model, one seed.</div>
    </>
  );
}

function Confusion({ model, tone, pct }: { model: Model; tone: string; pct: boolean }) {
  const cm = model.confusion;
  const labels = ["0 none", "1 mild", "2 moderate", "3 severe", "4 PDR"];
  return (
    <div>
      <h4 style={{ color: tone, margin: "0 0 .5rem", fontSize: ".95rem" }}>{model.label}</h4>
      <div className="cm">
        <div className="h" />{labels.map((l) => <div key={l} className="h">{l}</div>)}
        {cm.map((row, i) => {
          const sum = row.reduce((a, c) => a + c, 0);
          return [<div key={`h${i}`} className="h" style={{ textAlign: "right" }}>{labels[i]}</div>,
            ...row.map((v, j) => (
              <div key={`${i}${j}`} className={i === 1 ? "row1" : ""} title={`true ${labels[i]}, predicted ${labels[j]}: ${v} photos`}
                style={{ background: `color-mix(in srgb, ${tone} calc(${Math.round((100 * v) / sum)}% * var(--cellmax)), var(--deck))` }}>
                {pct ? `${Math.round((100 * v) / sum)}%` : v}</div>))];
        })}
      </div>
      <p className="small">Rows: true grade. Columns: predicted. Amber frame: the mild row.</p>
    </div>
  );
}

const METRICS: [string, keyof Model["history"][number]][] = [
  ["Grade 1 recall", "val_g1_recall"], ["QWK", "val_qwk"], ["Accuracy", "val_accuracy"], ["Macro-F1", "val_macro_f1"], ["Validation loss", "val_loss"], ["Training loss", "train_loss"],
];
function Curves({ r }: { r: Results }) {
  const [k, setK] = useState<keyof Model["history"][number]>("val_g1_recall");
  const W = 720, H = 300, P = { l: 46, r: 14, t: 14, b: 34 };
  const all = [r.models.base, r.models.mil];
  const vals = all.flatMap((m) => m.history.map((h) => h[k] as number));
  const lo = Math.min(...vals), hi = Math.max(...vals), pad = (hi - lo) * 0.1 || 0.05;
  const ymin = lo - pad, ymax = hi + pad, xmax = Math.max(...all.map((m) => m.history.length));
  const X = (e: number) => P.l + ((e - 1) / (xmax - 1)) * (W - P.l - P.r);
  const Y = (v: number) => H - P.b - ((v - ymin) / (ymax - ymin)) * (H - P.t - P.b);
  return (
    <>
      <div className="tabs" role="tablist">{METRICS.map(([n, kk]) => <button key={kk} className={k === kk ? "on" : ""} onClick={() => setK(kk)}>{n}</button>)}</div>
      <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto" }} role="img" aria-label="Training curves">
        {[0, 1, 2, 3, 4].map((i) => { const v = ymin + ((ymax - ymin) * i) / 4; return <g key={i}><line x1={P.l} x2={W - P.r} y1={Y(v)} y2={Y(v)} stroke="var(--rule)" /><text x={P.l - 8} y={Y(v) + 4} fill="var(--dim)" fontSize="11" textAnchor="end" fontFamily="ui-monospace,monospace">{v.toFixed(2)}</text></g>; })}
        {Array.from({ length: xmax }, (_, i) => i + 1).map((e) => <text key={e} x={X(e)} y={H - 10} fill="var(--dim)" fontSize="11" textAnchor="middle" fontFamily="ui-monospace,monospace">{e}</text>)}
        {all.map((m, mi) => {
          const col = mi === 0 ? PERI : TEAL;
          const pts = m.history.map((h) => `${X(h.epoch)},${Y(h[k] as number)}`).join(" ");
          const sel = m.history.find((h) => h.epoch === m.selectedEpoch)!;
          return <g key={mi}><polyline points={pts} fill="none" stroke={col} strokeWidth="2.4" />
            {m.history.map((h) => <circle key={h.epoch} cx={X(h.epoch)} cy={Y(h[k] as number)} r="3.5" fill={col}><title>{`${m.label}, epoch ${h.epoch}: ${(h[k] as number).toFixed(3)}`}</title></circle>)}
            <circle cx={X(sel.epoch)} cy={Y(sel[k] as number)} r="9" fill="none" stroke="var(--amber-b)" strokeWidth="2" /></g>;
        })}
      </svg>
      <p className="small">Per-epoch validation scores. The amber ring marks the epoch whose weights were kept for testing (baseline epoch {r.models.base.selectedEpoch}, tiled MIL epoch {r.models.mil.selectedEpoch}).
        The selection rule is known to be unstable and is on the to-do list.</p>
    </>
  );
}

function Lesions({ r }: { r: Results }) {
  return (
    <>
      {Object.entries(r.lesions).map(([key, label]) => {
        const b = r.models.base.lesionAuc[key], m = r.models.mil.lesionAuc[key];
        return (
          <div className="cmp" key={key} style={{ gridTemplateColumns: "minmax(120px,1fr) minmax(0,2.4fr)" }}>
            <div className="nm">{label}</div>
            <div>
              <div className="brow"><div className="track"><i style={{ width: `${100 * ((b - 0.9) / 0.1)}%`, background: PERI }} /></div><span className="v">{b.toFixed(3)}</span></div>
              <div className="brow"><div className="track"><i style={{ width: `${100 * ((m - 0.9) / 0.1)}%`, background: TEAL }} /></div><span className="v">{m.toFixed(3)}</span></div>
            </div>
          </div>);
      })}
      <p className="small">Test-set AUC per lesion, scale 0.90 to 1.00. Tiled MIL is ahead on microaneurysm, the lesion that defines Grade 1.</p>
    </>
  );
}

function Limits({ r }: { r: Results }) {
  const m = r.models.mil.headline, d = r.ddrBaseline;
  const L: [string, string][] = [
    ["Single seed, single run", "Each model was trained once (seed 42). Differences of a few points could change with another seed, and no confidence intervals are reported yet."],
    ["Image-level splits", "Train, validation and test are split by image, not by patient, so photos of the same patient may sit on both sides. 69 near-copies were removed by image fingerprint, which is weaker than a patient-level split."],
    ["No external validation for tiled MIL", `The tiled model has only been tested on the MMRDR test split. DDR, APTOS and Messidor-2 are pending.${d ? ` The baseline alone falls to ${d.accuracy.toFixed(3)} accuracy on DDR.` : ""}`],
    ["Heatmaps are not scored", "The attention maps have never been compared with expert lesion masks (pointing game, IoU against DDR masks is planned, not done), so they are a visual aid, not evidence."],
    ["Mild-case precision is modest", `Grade 1 precision is ${m.g1_precision.toFixed(3)} for tiled MIL: about half of the photos it calls mild are not. Recall is ${m.g1_recall.toFixed(3)}.`],
    ["Unstable checkpoint selection", "Validation Grade 1 recall moves a lot between epochs, so the kept checkpoint depends on the selection rule. Fixing it is the first item on the to-do list."],
    ["Other baselines not retrained", "Only the ConvNeXt-Tiny baseline and the tiled model have results so far. ResNet-50, Swin-Tiny and the dual-resolution reproduction are still to run."],
  ];
  const R: [string, string, string][] = [
    ["Frozen MMRDR split, duplicate removal, two training runs, first test results", "done", "Done"],
    ["Baseline checked on DDR; cloud demo scripts rehearsed", "done", "Done"],
    ["Web app prototype with demo mode (this site)", "done", "Done"],
    ["Fix the checkpoint-selection rule and retrain", "next", "Next"],
    ["Retrain the other baselines", "next", "Next"],
    ["Run the tiled model on DDR, APTOS and Messidor-2", "next", "Next"],
    ["Score heatmaps against DDR lesion masks", "plan", "Planned"],
    ["Attach the trained checkpoint to this site for live grading", "plan", "Planned"],
  ];
  return (
    <>
      {L.map(([t, dd]) => <div className="row" key={t}><span><b>{t}</b><span className="d">{dd}</span></span><span className="pill open">open</span></div>)}
      <h3 style={{ margin: "1.6rem 0 .4rem", fontSize: "1.05rem" }}>Roadmap</h3>
      {R.map(([t, c, l]) => <div className="row" key={t}><span className="d" style={{ color: "var(--bone)" }}>{t}</span><span className={`pill ${c}`}>{l}</span></div>)}
    </>
  );
}

function Acc({ title, children, open }: { title: string; children: React.ReactNode; open?: boolean }) {
  return <details className="acc" open={open}><summary>{title}</summary><div className="body">{children}</div></details>;
}

export default function Research() {
  const [r, setR] = useState<Results | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [pct, setPct] = useState(false);
  useEffect(() => { getJSON<Results>("/api/results").then(setR).catch((e) => setErr(String(e))); }, []);
  return (
    <div className="wrap page">
      <h1>For researchers</h1>
      <p className="lead">The detail behind the demo. Every figure is read from <span className="mono">results/</span>; nothing is rounded up.</p>
      {err && <div className="err"><b>Results could not be loaded.</b><br />Start the API with <span className="mono">app/.venv/bin/uvicorn app.api:app --port 8000</span>.</div>}
      {r && (
        <>
          <Acc title="Results: tiled MIL against the baseline" open><Compare r={r} /></Acc>
          <Acc title="Where the errors go: confusion matrices">
            <div className="tabs"><button className={!pct ? "on" : ""} onClick={() => setPct(false)}>Counts</button><button className={pct ? "on" : ""} onClick={() => setPct(true)}>% of each true grade</button></div>
            <div className="two"><Confusion model={r.models.base} tone={PERI} pct={pct} /><Confusion model={r.models.mil} tone={TEAL} pct={pct} /></div>
          </Acc>
          <Acc title="Training curves"><Curves r={r} /></Acc>
          <Acc title="Lesion detection"><Lesions r={r} /></Acc>
          <Acc title="Method and explainability">
            <div className="prose">
              <p>Grade 1 (mild) is defined only by microaneurysms, red dots a few pixels wide. Shrinking a 1536 px retina to 224 px keeps about 1/6.9 of the width and blurs them away. The tiled model instead crops the black border, resizes the retina to 1536 px, cuts up to 16 tiles of 384 x 384 px (tiles under 25% retina are dropped), encodes every tile with a shared ConvNeXt-Tiny (not ResNet), and pools them with gated attention (Ilse et al., 2018). A 5-class grade head and a 7-output lesion head read the pooled feature.</p>
              <p>The heatmap is the attention weight of each tile painted back onto the 1536 px canvas (averaged where tiles overlap), stretched from least to most attended tile inside the retina, blurred with a Gaussian of radius one fourteenth of the image, and blended with a black-red-yellow-white scale. Each cell is a 384 px tile, so it is coarse by design.</p>
              <p><b>Planned, not done:</b> scoring the heatmaps against doctor-drawn DDR lesion masks with the pointing game and IoU. Until then the maps are a visual aid, not evidence.</p>
            </div>
          </Acc>
          <Acc title="Limitations and roadmap"><Limits r={r} /></Acc>
          {r.ddrBaseline && <p className="small" style={{ textAlign: "center" }}>External check: the baseline scores {r.ddrBaseline.accuracy.toFixed(3)} accuracy and {r.ddrBaseline.g1_recall.toFixed(3)} Grade 1 recall on DDR ({r.ddrBaseline.n.toLocaleString()} photos). The tiled model has not been run there yet.</p>}
        </>)}
    </div>
  );
}
