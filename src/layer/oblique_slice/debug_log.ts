export const slicerCostLogging = (() => {
  try {
    return globalThis.localStorage?.getItem("ichnaea:debug:slicer") === "1";
  } catch {
    return false;
  }
})();

interface ViewStats {
  renders: number;
  ms: number;
  viewport: string;
  levels: string;
}

const stats = new Map<number, ViewStats>();
const ids = new WeakMap<object, number>();
let nextId = 1;

function entry(view: object) {
  let id = ids.get(view);
  if (id === undefined) {
    id = nextId++;
    ids.set(view, id);
  }
  let s = stats.get(id);
  if (s === undefined) {
    s = { renders: 0, ms: 0, viewport: "", levels: "" };
    stats.set(id, s);
  }
  return s;
}

export function recordRender(view: object, ms: number, viewport: string) {
  const s = entry(view);
  s.renders += 1;
  s.ms += ms;
  s.viewport = viewport;
}

export function recordLevels(view: object, levels: string) {
  if (!slicerCostLogging) return;
  entry(view).levels = levels;
}

if (slicerCostLogging) {
  console.log("[slicer-cost] enabled");
  setInterval(() => {
    for (const [id, s] of stats) {
      if (s.renders === 0) continue;
      console.log(
        `[slicer-cost] view ${id}: ${s.renders} renders/s, ${(s.ms / s.renders).toFixed(1)} ms each (GPU-synced), ${s.viewport}, levels ${s.levels}`,
      );
      s.renders = 0;
      s.ms = 0;
    }
  }, 1000);
}
