import {
  getNextMarkGeneration,
  withChunkManager,
} from "#src/chunk_manager/backend.js";
import { ChunkPriorityTier, ChunkState } from "#src/chunk_manager/base.js";
import {
  SLAB_RENDER_LAYER_RPC_ID,
  SLAB_RENDER_LAYER_UPDATE_SOURCES_RPC_ID,
  withinChunkBudget,
} from "#src/layer/oblique_slice/base.js";
import type {
  RenderedViewBackend,
  RenderLayerBackendAttachment,
} from "#src/render_layer_backend.js";
import { RenderLayerBackend } from "#src/render_layer_backend.js";
import type { SharedWatchableValue } from "#src/shared_watchable_value.js";
import type {
  SliceViewBackend,
  SliceViewChunk,
} from "#src/sliceview/backend.js";
import {
  BASE_PRIORITY,
  deserializeTransformedSources,
  getPrefetchChunkOffsets,
  PREFETCH_ENTRY_SIZE,
  SCALE_PRIORITY_MULTIPLIER,
} from "#src/sliceview/backend.js";
import type {
  SliceViewBase,
  SliceViewRenderLayer,
  TransformedSource,
} from "#src/sliceview/base.js";
import {
  filterVisibleSources,
  forEachVisibleVolumetricChunk,
} from "#src/sliceview/base.js";
import type { VolumeChunkSource } from "#src/sliceview/volume/backend.js";
import { vec3 } from "#src/util/geom.js";
import {
  getBasePriority,
  getPriorityTier,
} from "#src/visibility_priority/backend.js";
import type { RPC } from "#src/worker_rpc.js";
import { registerRPC, registerSharedObject } from "#src/worker_rpc.js";

interface SlabAttachmentState {
  transformedSources: TransformedSource<any>[][];
}

const tempChunkPosition = vec3.create();
const tempCenter = vec3.create();
const tempChunkSize = vec3.create();

// The slab's chunks: the levels a 2D panel would load for the view's zoom,
// within the frustum of the view's orthographic camera (depth = the slab).
// Chunk sources are shared with every other layer on the same volume.
@registerSharedObject(SLAB_RENDER_LAYER_RPC_ID)
export class SlabRenderLayerBackend extends withChunkManager(
  RenderLayerBackend,
) {
  localPosition: SharedWatchableValue<Float32Array>;
  renderScaleTarget: SharedWatchableValue<number>;

  constructor(rpc: RPC, options: any) {
    super(rpc, options);
    this.localPosition = rpc.get(options.localPosition);
    this.renderScaleTarget = rpc.get(options.renderScaleTarget);
    const schedule = () => this.chunkManager.scheduleUpdateChunkPriorities();
    this.registerDisposer(this.localPosition.changed.add(schedule));
    this.registerDisposer(this.renderScaleTarget.changed.add(schedule));
    this.registerDisposer(
      this.chunkManager.recomputeChunkPriorities.add(() =>
        this.recomputeChunkPriorities(),
      ),
    );
  }

  attach(
    attachment: RenderLayerBackendAttachment<
      RenderedViewBackend,
      SlabAttachmentState
    >,
  ) {
    const schedule = () => this.chunkManager.scheduleUpdateChunkPriorities();
    const { view } = attachment;
    attachment.registerDisposer(schedule);
    attachment.registerDisposer(
      view.projectionParameters.changed.add(schedule),
    );
    attachment.registerDisposer(view.visibility.changed.add(schedule));
    attachment.state = { transformedSources: [] };
  }

  private recomputeChunkPriorities() {
    for (const attachment of this.attachments.values()) {
      const { view } = attachment;
      const visibility = view.visibility.value;
      if (visibility === Number.NEGATIVE_INFINITY) continue;
      const state = attachment.state as SlabAttachmentState | undefined;
      const sources = state?.transformedSources[0];
      if (sources === undefined || sources.length === 0) continue;
      const projectionParameters = view.projectionParameters.value;
      const priorityTier = getPriorityTier(visibility);
      const basePriority = getBasePriority(visibility) + BASE_PRIORITY;
      const { chunkManager } = this;
      chunkManager.registerLayer(this);
      const { velocityEstimator } = view as unknown as SliceViewBackend;
      const prefetch =
        chunkManager.queueManager.enablePrefetch.value &&
        velocityEstimator !== undefined;
      const visibleChunks: SliceViewChunk[] = [];
      let markGeneration = 0;
      const request = (
        tsource: TransformedSource<any, any>,
        priority: number,
      ) => {
        const source = tsource.source as unknown as VolumeChunkSource;
        const chunk = source.getChunk(tsource.curPositionInChunks);
        ++this.numVisibleChunksNeeded;
        chunkManager.requestChunk(chunk, priorityTier, priority);
        if (chunk.state === ChunkState.GPU_MEMORY) {
          ++this.numVisibleChunksAvailable;
        }
        chunk.markGeneration = markGeneration;
        visibleChunks.push(chunk);
      };
      const requestPrefetch = (
        tsource: TransformedSource<any, any>,
        levelPriority: number,
      ) => {
        const offsets = getPrefetchChunkOffsets(velocityEstimator, tsource);
        if (offsets.length === 0) return;
        const source = tsource.source as unknown as VolumeChunkSource;
        const { curPositionInChunks } = tsource;
        for (const visible of visibleChunks) {
          curPositionInChunks.set(visible.chunkGridPosition);
          for (let j = 0; j < offsets.length; ) {
            const chunkDim = offsets[j];
            const oldIndex = curPositionInChunks[chunkDim];
            const newIndex = oldIndex + offsets[j + 1];
            if (newIndex < offsets[j + 2] || newIndex > offsets[j + 3]) {
              j = offsets[j + 5];
              continue;
            }
            curPositionInChunks[chunkDim] = newIndex;
            const chunk = source.getChunk(curPositionInChunks);
            curPositionInChunks[chunkDim] = oldIndex;
            if (chunk.markGeneration === markGeneration) {
              j = offsets[j + 5];
              continue;
            }
            chunkManager.requestChunk(
              chunk,
              ChunkPriorityTier.PREFETCH,
              levelPriority + offsets[j + 4],
            );
            ++this.numPrefetchChunksNeeded;
            if (chunk.state === ChunkState.GPU_MEMORY) {
              ++this.numPrefetchChunksAvailable;
            }
            j += PREFETCH_ENTRY_SIZE;
          }
        }
      };
      // Like the 2D panels: every level the zoom allows, coarser first.
      const levels = withinChunkBudget(
        Array.from(
          filterVisibleSources(
            view as unknown as SliceViewBase,
            this as unknown as SliceViewRenderLayer,
            sources,
          ),
        ),
        (tsource) => {
          let count = 0;
          forEachVisibleVolumetricChunk(
            projectionParameters as any,
            this.localPosition.value,
            tsource,
            () => ++count,
          );
          return count;
        },
      );
      levels.forEach((tsource, i) => {
        const levelPriority =
          basePriority + SCALE_PRIORITY_MULTIPLIER * (levels.length - 1 - i);
        const { chunkLayout } = tsource;
        chunkLayout.globalToLocalSpatial(
          tempCenter,
          (projectionParameters as any).centerDataPosition,
        );
        vec3.copy(tempChunkSize, chunkLayout.size);
        visibleChunks.length = 0;
        markGeneration = getNextMarkGeneration();
        forEachVisibleVolumetricChunk(
          projectionParameters as any,
          this.localPosition.value,
          tsource,
          (positionInChunks) => {
            vec3.multiply(tempChunkPosition, positionInChunks, tempChunkSize);
            request(
              tsource,
              levelPriority - vec3.distance(tempCenter, tempChunkPosition),
            );
          },
        );
        if (prefetch) requestPrefetch(tsource, levelPriority);
      });
    }
  }
}

registerRPC(SLAB_RENDER_LAYER_UPDATE_SOURCES_RPC_ID, function (x) {
  const view = this.get(x.view) as RenderedViewBackend;
  const layer = this.get(x.layer) as SlabRenderLayerBackend;
  const attachment = layer.attachments.get(view) as
    | RenderLayerBackendAttachment<RenderedViewBackend, SlabAttachmentState>
    | undefined;
  if (attachment === undefined) return;
  attachment.state!.transformedSources = deserializeTransformedSources<
    VolumeChunkSource,
    any
  >(this, x.sources, layer);
  layer.chunkManager.scheduleUpdateChunkPriorities();
});
