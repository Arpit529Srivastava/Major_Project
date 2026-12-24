export type Check = { name: string; status: "pass" | "warn" | "fail"; detail: string };
export type Tile = { x: number; y: number; s: number; f: number };
export type Payload = {
  checks: Check[]; valid: boolean; reason: string; orig: string; origW: number; origH: number; crop: string; heat: string;
  bbox: [number, number, number, number]; tiles: Tile[]; weights: number[]; grade: number[]; lesion: number[];
  sample: boolean; ribText: string; kind: "live" | "sample" | "demo"; badge: string; delay: number; demoId?: string; gradeNames: string[]; gradeShort: string[]; colors: string[]; lesions: string[];
};
export type DemoPhoto = { file: string; id: string; grade: number; lesions: string[]; thumb: string; url: string };
export type Health = { ok: boolean; demo: boolean; demoPhotos: number; scenarios: { key: string; title: string }[] };
export type Model = {
  label: string;
  headline: { accuracy: number; macro_f1: number; qwk: number; g1_recall: number; g1_precision: number; ma_auc: number; n: number };
  perGrade: Record<string, { precision: number; recall: number; support: number }>;
  confusion: number[][];
  lesionAuc: Record<string, number>;
  selectedEpoch: number;
  history: { epoch: number; train_loss: number; val_loss: number; val_accuracy: number; val_macro_f1: number; val_qwk: number; val_g1_recall: number; minutes: number }[];
};
export type Results = {
  models: { mil: Model; base: Model };
  lesions: Record<string, string>; gradeShort: string[]; gradeColors: string[];
  ddrBaseline: { n: number; accuracy: number; qwk: number; g1_recall: number } | null;
};

export async function getJSON<T>(url: string): Promise<T> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
  return r.json();
}
export async function postAnalyze(file: File | null, scenario: string, signal?: AbortSignal): Promise<Payload> {
  const f = new FormData();
  f.append("scenario", scenario);
  let url = "/api/sample";
  if (file) { f.append("file", file); url = "/api/analyze"; }
  const r = await fetch(url, { method: "POST", body: f, signal });
  if (!r.ok) {
    let msg = await r.text();
    try { msg = JSON.parse(msg).detail || msg; } catch {}
    throw new Error(msg);
  }
  return r.json();
}
