export enum ObliqueSliceProjection {
  NONE = 0,
  MIN = 1,
  MAX = 2,
}

export const SLAB_RENDER_LAYER_RPC_ID = "oblique_slice/SlabRenderLayer";
export const SLAB_RENDER_LAYER_UPDATE_SOURCES_RPC_ID =
  "oblique_slice/SlabRenderLayer/update";

export const SLAB_LEVEL_CHUNK_BUDGET = 256;

export function withinChunkBudget<Level>(
  coarseToFine: readonly Level[],
  countChunks: (level: Level) => number,
): Level[] {
  const levels: Level[] = [];
  for (const level of coarseToFine) {
    if (levels.length > 0 && countChunks(level) > SLAB_LEVEL_CHUNK_BUDGET) {
      break;
    }
    levels.push(level);
  }
  return levels;
}
