export const GRADE_COLORS = ["#56B4E9", "#F0E442", "#E69F00", "#D55E00", "#CC79A7"];

export type MmrdrItem = { id: string; grade: number; split: "train" | "val" | "test"; lesions: string[] };
export type DdrItem = { id: string; grade: number; lesions: string[]; area: Record<string, number> };

export const LESION_KEYS = ["microaneurysm", "hard_exudate", "intraretinal_hemorrhage", "vb_irma", "neovascularization", "vitreous_hemorrhage", "retinal_detachment"] as const;
export const LESION_NAMES: Record<string, string> = {
  microaneurysm: "Microaneurysm", hard_exudate: "Hard exudate", intraretinal_hemorrhage: "Intraretinal haemorrhage", vb_irma: "VB / IRMA",
  neovascularization: "Neovascularisation", vitreous_hemorrhage: "Vitreous haemorrhage", retinal_detachment: "Retinal detachment",
};

/** DDR pixel-mask classes and the colours they are drawn in on the _marked images. */
export const MASKS: { code: string; name: string; color: string; what: string }[] = [
  { code: "MA", name: "Microaneurysm", color: "rgb(255,60,90)", what: "Tiny red dots, swellings in the walls of the smallest vessels." },
  { code: "HE", name: "Haemorrhage", color: "rgb(200,60,255)", what: "Dot and blot bleeds inside the retina." },
  { code: "EX", name: "Hard exudate", color: "rgb(255,214,10)", what: "Yellow fatty deposits that leak from damaged vessels." },
  { code: "SE", name: "Soft exudate", color: "rgb(40,220,255)", what: "Cotton-wool spots: pale, fluffy patches from blocked tiny vessels." },
];
export const MASK_BY_CODE = Object.fromEntries(MASKS.map((m) => [m.code, m]));

export const OTHER_LESIONS: { name: string; what: string }[] = [
  { name: "Intraretinal haemorrhage", what: "Bleeding within the retina; spread across four quadrants defines Stage 3." },
  { name: "VB / IRMA", what: "Venous beading and intraretinal microvascular abnormalities: beaded veins and tiny abnormal vessel loops." },
  { name: "Neovascularisation", what: "Fragile new vessels growing where they should not. Defines Stage 4." },
  { name: "Vitreous haemorrhage", what: "Blood leaking into the gel in front of the retina. Stage 4." },
  { name: "Retinal detachment", what: "The retina lifting away from the back of the eye. A late complication." },
];

export type Stage = {
  grade: number; short: string; name: string; rule: string; signs: string[]; notice: string; hard?: string;
};
export const STAGES: Stage[] = [
  { grade: 0, short: "No DR", name: "No diabetic retinopathy", rule: "No visible lesions. The retina looks healthy.",
    signs: ["No red dots, bleeds or yellow deposits", "Normal vessels, disc and macula"],
    notice: "Nothing to find. The risk here is a false alarm: reading normal retinal texture or a vessel crossing as a lesion." },
  { grade: 1, short: "Stage 1", name: "Mild non-proliferative DR", rule: "Microaneurysms only. Nothing else is visible.",
    signs: ["A few tiny red dots (microaneurysms)", "No haemorrhages, no exudates", "Usually no symptoms"],
    notice: "A handful of dots, anywhere on the retina, each only a few pixels wide.",
    hard: "The dots are a few pixels wide, so they vanish when the photo is shrunk to 224 px. That is why the model reads full-detail tiles instead." },
  { grade: 2, short: "Stage 2", name: "Moderate non-proliferative DR", rule: "More than just microaneurysms, but less than severe.",
    signs: ["Dot and blot haemorrhages", "Hard exudates (yellow deposits)", "Cotton-wool spots", "Venous beading at most minimal"],
    notice: "A mix of lesion types. The line with Stage 1 and Stage 3 is blurry, and it is where human graders disagree most." },
  { grade: 3, short: "Stage 3", name: "Severe non-proliferative DR", rule: "Any one of the 4-2-1 signs.",
    signs: ["4: intraretinal haemorrhages in all four quadrants", "2: definite venous beading in two quadrants", "1: IRMA in at least one quadrant", "Still no new vessels"],
    notice: "How widely the lesions spread across the retina, not just that they exist. Attention over many tiles matters here." },
  { grade: 4, short: "Stage 4", name: "Proliferative DR", rule: "New vessels and/or vitreous or pre-retinal haemorrhage.",
    signs: ["Neovascularisation: fragile new vessels", "Vitreous or pre-retinal haemorrhage", "Can lead to retinal detachment"],
    notice: "Tufts of new vessels and large bleeds. This is the sight-threatening stage." },
];

export async function loadJson<T>(path: string): Promise<T | null> {
  try {
    const r = await fetch(path);
    if (!r.ok) return null;
    return (await r.json()) as T;
  } catch { return null; }
}
