"use client";
import { useEffect, useMemo, useRef, useState } from "react";
import Lightbox, { type LightItem } from "@/components/Lightbox";
import {
  GRADE_COLORS, LESION_KEYS, LESION_NAMES, MASKS, MASK_BY_CODE, OTHER_LESIONS, STAGES, loadJson,
  type DdrItem, type MmrdrItem,
} from "@/lib/dataset";

const PAGE = 96;
const mm = (id: string) => `/dataset/mmrdr/${id}.jpg`;
const dd = (id: string, marked: boolean) => `/dataset/ddr/${id}_${marked ? "marked" : "plain"}.jpg`;

export default function DatasetPage() {
  const [mmrdr, setMmrdr] = useState<MmrdrItem[] | null>(null);
  const [ddr, setDdr] = useState<DdrItem[] | null>(null);
  const [loaded, setLoaded] = useState(false);
  const [grade, setGrade] = useState(1);
  const [marked, setMarked] = useState(true);
  const [allStages, setAllStages] = useState(false);
  const [lesion, setLesion] = useState("any");
  const [split, setSplit] = useState("any");
  const [shown, setShown] = useState(PAGE);
  const [lb, setLb] = useState<{ kind: "ddr" | "atlas" | "strip"; i: number } | null>(null);
  const sentinel = useRef<HTMLDivElement>(null);

  useEffect(() => {
    Promise.all([loadJson<MmrdrItem[]>("/dataset/mmrdr_manifest.json"), loadJson<DdrItem[]>("/dataset/ddr_manifest.json")]).then(([a, b]) => {
      setMmrdr(a); setDdr(b); setLoaded(true);
    });
  }, []);

  const stage = STAGES[grade];
  const color = GRADE_COLORS[grade];

  const counts = useMemo(() => {
    const m = [0, 0, 0, 0, 0], d = [0, 0, 0, 0, 0];
    mmrdr?.forEach((x) => m[x.grade]++); ddr?.forEach((x) => d[x.grade]++);
    return { m, d };
  }, [mmrdr, ddr]);

  const featured = useMemo(() => {
    const out: (DdrItem | null)[] = [null, null, null, null, null];
    const score = (x: DdrItem) => (x.grade === 1 ? (x.lesions.length === 1 && x.lesions[0] === "MA" ? 1000 + (x.area.MA || 0) : 0) : x.lesions.length * 1000 + Object.values(x.area).reduce((a, b) => a + b, 0));
    ddr?.forEach((x) => { const cur = out[x.grade]; if (!cur || score(x) > score(cur)) out[x.grade] = x; });
    return out;
  }, [ddr]);

  const ddrStage = useMemo(() => (ddr ?? []).filter((x) => x.grade === grade), [ddr, grade]);
  const atlas = useMemo(() => (mmrdr ?? []).filter((x) =>
    (allStages || x.grade === grade) && (lesion === "any" || x.lesions.includes(lesion)) && (split === "any" || x.split === split)), [mmrdr, allStages, grade, lesion, split]);
  const poolForFilters = useMemo(() => (mmrdr ?? []).filter((x) => allStages || x.grade === grade), [mmrdr, allStages, grade]);
  const lesionCounts = useMemo(() => {
    const c: Record<string, number> = {};
    poolForFilters.forEach((x) => x.lesions.forEach((l) => (c[l] = (c[l] || 0) + 1)));
    return c;
  }, [poolForFilters]);
  const splitCounts = useMemo(() => {
    const c: Record<string, number> = { train: 0, val: 0, test: 0 };
    poolForFilters.filter((x) => lesion === "any" || x.lesions.includes(lesion)).forEach((x) => c[x.split]++);
    return c;
  }, [poolForFilters, lesion]);

  useEffect(() => { setShown(PAGE); }, [grade, allStages, lesion, split]);
  useEffect(() => {
    const el = sentinel.current; if (!el) return;
    const io = new IntersectionObserver((es) => { if (es.some((e) => e.isIntersecting)) setShown((n) => n + PAGE); }, { rootMargin: "600px" });
    io.observe(el); return () => io.disconnect();
  }, [atlas.length, loaded]);

  const ddrItem = (x: DdrItem): LightItem => ({
    src: dd(x.id, false), markedSrc: dd(x.id, true), title: `DDR photo ${x.id}`, grade: x.grade, color: GRADE_COLORS[x.grade],
    chips: x.lesions.map((c) => ({ label: MASK_BY_CODE[c]?.name ?? c, color: MASK_BY_CODE[c]?.color })),
    source: "DDR: external dataset with pixel-level lesion masks (sample).", note: "Turn marking on to see the mask drawn over each lesion class.",
  });
  const mmItem = (x: MmrdrItem): LightItem => ({
    src: mm(x.id), title: `MMRDR photo ${x.id}`, grade: x.grade, color: GRADE_COLORS[x.grade],
    chips: x.lesions.map((l) => ({ label: LESION_NAMES[l] ?? l })),
    source: `MMRDR (main training data), ${x.split} split. Lesion chips are image-level labels, not drawn masks.`,
    note: "Shown as a 256 px thumbnail. At this size small lesions can be invisible; the model reads full-resolution tiles.",
  });
  const stripItems = useMemo<LightItem[]>(() => [0, 1, 2, 3, 4].map((g) => {
    if (g === 0) { const x = mmrdr?.find((m) => m.grade === 0); return x ? mmItem(x) : null; }
    const f = featured[g]; return f ? ddrItem(f) : null;
  }).filter(Boolean) as LightItem[], [mmrdr, featured]); // eslint-disable-line react-hooks/exhaustive-deps
  const lbItems: LightItem[] = lb?.kind === "ddr" ? ddrStage.map(ddrItem) : lb?.kind === "atlas" ? atlas.slice(0, shown).map(mmItem) : stripItems;

  if (loaded && !mmrdr && !ddr) {
    return (
      <div className="wrap page"><h1>Dataset atlas</h1>
        <div className="err"><b>The sample images were not found.</b><br />They are kept out of git. Place them in <span className="mono">web/public/dataset/</span>
          (<span className="mono">mmrdr/</span>, <span className="mono">ddr/</span> and the two manifest files), then reload.</div></div>
    );
  }

  const stripFeat = (g: number) => (g === 0 ? (mmrdr?.find((m) => m.grade === 0) ? { src: mm(mmrdr!.find((m) => m.grade === 0)!.id), tag: "photo" } : null)
    : featured[g] ? { src: dd(featured[g]!.id, marked), tag: marked ? "marked" : "plain" } : null);
  const feat = featured[grade];
  const totalMm = mmrdr?.length ?? 0;

  return (
    <div className="wrap page atlas">
      <h1>Dataset atlas</h1>
      <p className="lead">A browsable sample of the retina photos behind the project, sorted by stage. Pick a stage to see what defines it and what it looks like.</p>

      <div className="stagebar" role="tablist" aria-label="Diabetic retinopathy stage">
        {STAGES.map((s) => (
          <button key={s.grade} role="tab" aria-selected={grade === s.grade} className={grade === s.grade ? "on" : ""}
            style={{ ["--c" as string]: GRADE_COLORS[s.grade] }} onClick={() => setGrade(s.grade)}>
            <i />
            <b>{s.grade === 0 ? "No DR" : `Stage ${s.grade}`}</b>
            <span>{["", "Mild", "Moderate", "Severe", "Proliferative"][s.grade] || "Healthy"}</span>
            <em className="mono">{counts.m[s.grade]} photos{counts.d[s.grade] ? ` + ${counts.d[s.grade]} marked` : ""}</em>
          </button>))}
      </div>

      <section className="dcard" style={{ ["--c" as string]: color }}>
        <div className="dtext">
          <div className="dgrade mono">Grade {stage.grade}</div>
          <h2>{stage.grade === 0 ? "No DR" : `Stage ${stage.grade}`}: {stage.name}</h2>
          <p className="drule">{stage.rule}</p>
          <h3>What defines it</h3>
          <ul>{stage.signs.map((s) => <li key={s}>{s}</li>)}</ul>
          <h3>What the model must notice</h3>
          <p>{stage.notice}</p>
          {stage.hard && <div className="callout"><b>Why this stage is hard.</b> {stage.hard}</div>}
          <p className="small">Based on the international (ICDR) clinical severity scale.</p>
        </div>
        <div className="dpair">
          {feat ? (
            <>
              <div className="dpair-head">
                <span className="small">DDR example with lesions {marked ? "marked" : "unmarked"}</span>
                <label className="switch"><input type="checkbox" checked={marked} onChange={(e) => setMarked(e.target.checked)} /> Show lesion marking</label>
              </div>
              <button className="dpic" onClick={() => setLb({ kind: "ddr", i: Math.max(0, ddrStage.findIndex((x) => x.id === feat.id)) })} aria-label="Open large view">
                <img src={dd(feat.id, marked)} alt={`Stage ${grade} example`} />
              </button>
              <div className="lb-chips">{feat.lesions.map((c) => <span key={c} className="dchip"><i style={{ background: MASK_BY_CODE[c]?.color }} />{MASK_BY_CODE[c]?.name ?? c}</span>)}</div>
            </>
          ) : (
            <>
              <div className="dpair-head"><span className="small">MMRDR example</span></div>
              {mmrdr?.find((m) => m.grade === grade) && <img className="dpic-plain" src={mm(mmrdr.find((m) => m.grade === grade)!.id)} alt="No DR example" />}
              <p className="small">The DDR sample has no marked Stage 0 photos, so Stage 0 examples come from MMRDR.</p>
            </>
          )}
        </div>
      </section>

      <h2 className="dh2">The five stages side by side</h2>
      <div className="strip">
        {[0, 1, 2, 3, 4].map((g) => {
          const f = stripFeat(g);
          return (
            <button key={g} className={`sitem ${g === grade ? "on" : ""}`} style={{ ["--c" as string]: GRADE_COLORS[g] }}
              onClick={() => { setGrade(g); setLb({ kind: "strip", i: g }); }} aria-label={`Open stage ${g} example`}>
              <div className="simg">{f ? <img loading="lazy" src={f.src} alt={`Stage ${g} example`} /> : <span className="small">no sample</span>}</div>
              <b>{g === 0 ? "No DR" : `Stage ${g}`}</b><small>{f?.tag === "marked" ? "lesions marked" : f?.tag === "plain" ? "unmarked" : ""}</small>
            </button>);
        })}
      </div>

      <h2 className="dh2">Lesion legend</h2>
      <p className="dsub">DDR comes with pixel-level masks. These four colours are drawn on the marked photos.</p>
      <div className="legendgrid">
        {MASKS.map((m) => (
          <div className="lg" key={m.code}><i style={{ background: m.color }} /><div><b>{m.name}</b><span>{m.what}</span></div></div>))}
      </div>
      <p className="dsub" style={{ marginTop: "1.4rem" }}>MMRDR has image-level labels for seven lesion types, with no drawn masks. The other types you will meet:</p>
      <div className="legendgrid">
        {OTHER_LESIONS.map((m) => (<div className="lg" key={m.name}><i className="ring" /><div><b>{m.name}</b><span>{m.what}</span></div></div>))}
      </div>

      <div className="dhead">
        <div><h2 className="dh2" style={{ margin: 0 }}>Marked examples: {grade === 0 ? "No DR" : `Stage ${grade}`}</h2>
          <p className="dsub" style={{ margin: ".3rem 0 0" }}>From DDR, the external dataset with pixel-level masks. Click a photo for a large view.</p></div>
        <label className="switch big"><input type="checkbox" checked={marked} onChange={(e) => setMarked(e.target.checked)} /> Show lesion marking</label>
      </div>
      {ddrStage.length ? (
        <div className="egrid">
          {ddrStage.map((x, i) => (
            <button key={x.id} className="ethumb" onClick={() => setLb({ kind: "ddr", i })} aria-label={`Open DDR photo ${x.id}`}>
              <img loading="lazy" decoding="async" src={dd(x.id, marked)} alt={`DDR stage ${grade} photo`} />
              <span className="tags">{x.lesions.map((c) => <i key={c} style={{ background: MASK_BY_CODE[c]?.color }} title={MASK_BY_CODE[c]?.name} />)}</span>
            </button>))}
        </div>) : <div className="callout">The DDR sample has no marked photos for this stage. Browse the MMRDR atlas below instead.</div>}

      <div className="dhead" style={{ marginTop: "3.4rem" }}>
        <div><h2 className="dh2" style={{ margin: 0 }}>MMRDR atlas</h2>
          <p className="dsub" style={{ margin: ".3rem 0 0" }}>The project&apos;s main training data. Filter by stage, lesion label and split.</p></div>
        <div className="mono count" aria-live="polite">Showing {Math.min(shown, atlas.length).toLocaleString()} of {atlas.length.toLocaleString()}
          {atlas.length !== totalMm ? ` (sample of ${totalMm.toLocaleString()})` : " in this sample"}</div>
      </div>
      <div className="filters">
        <div className="fgroup"><span>Stage</span>
          <button className={!allStages ? "on" : ""} onClick={() => setAllStages(false)}>{grade === 0 ? "No DR" : `Stage ${grade}`}</button>
          <button className={allStages ? "on" : ""} onClick={() => setAllStages(true)}>All stages</button></div>
        <div className="fgroup"><span>Split</span>
          {["any", "train", "val", "test"].map((s) => <button key={s} className={split === s ? "on" : ""} onClick={() => setSplit(s)}>{s === "any" ? "All" : s}{s !== "any" ? <em>{splitCounts[s]}</em> : null}</button>)}</div>
        <div className="fgroup wide"><span>Lesion label</span>
          <button className={lesion === "any" ? "on" : ""} onClick={() => setLesion("any")}>Any</button>
          {LESION_KEYS.map((k) => <button key={k} className={lesion === k ? "on" : ""} onClick={() => setLesion(k)} disabled={!lesionCounts[k]}>{LESION_NAMES[k]}<em>{lesionCounts[k] || 0}</em></button>)}</div>
      </div>
      <div className="agrid" style={{ ["--c" as string]: color }}>
        {atlas.slice(0, shown).map((x, i) => (
          <button key={x.id} className="athumb" style={{ ["--g" as string]: GRADE_COLORS[x.grade] }} onClick={() => setLb({ kind: "atlas", i })}
            aria-label={`Open MMRDR photo ${x.id}, stage ${x.grade}`} title={`${x.id}: stage ${x.grade}${x.lesions.length ? ", " + x.lesions.map((l) => LESION_NAMES[l]).join(", ") : ""}`}>
            <img loading="lazy" decoding="async" width={256} height={256} src={mm(x.id)} alt="" />
          </button>))}
      </div>
      {atlas.length === 0 && loaded && <div className="callout">No photos match these filters.</div>}
      <div ref={sentinel} style={{ height: 1 }} />
      {shown < atlas.length && <p className="small" style={{ textAlign: "center" }}>Loading more as you scroll...</p>}

      <div className="source">
        <h3>Where these come from</h3>
        <p><b>MMRDR</b> is the project&apos;s main data: 11,118 colour fundus photos with a DR grade (0 to 4) and seven lesion labels, split into train, validation and test.
          This page shows a sample of {totalMm.toLocaleString()} ({counts.m.join(" / ")} per stage 0 to 4) as 256 px thumbnails. The thumbnails are downsized for browsing; the model itself reads 384 px tiles cut from a 1536 px retina.</p>
        <p><b>DDR</b> is an external dataset with pixel-level lesion masks (MA, HE, EX, SE). This page shows {ddr?.length ?? 0} sample photos, {counts.d.slice(1).join(" each / ")} for stages 1 to 4. It has no marked stage-0 set, so Stage 0 comes from MMRDR.</p>
        <p className="small">Research prototype, not a medical device and not for clinical use. Images are for explaining the method to reviewers, not for diagnosis.</p>
      </div>

      {lb && lbItems.length > 0 && <Lightbox items={lbItems} index={Math.min(lb.i, lbItems.length - 1)} marked={marked} onMarked={setMarked}
        onIndex={(i) => setLb({ ...lb, i })} onClose={() => setLb(null)} />}
    </div>
  );
}
