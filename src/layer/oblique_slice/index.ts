import type { ManagedUserLayer, VisibleLayerInfo } from "#src/layer/index.js";
import { registerLayerType, UserLayer } from "#src/layer/index.js";
import { ObliqueSliceProjection } from "#src/layer/oblique_slice/base.js";
import {
  capPolygon,
  slicerFrame,
  SPATIAL_NAMES,
} from "#src/layer/oblique_slice/frame.js";
import {
  GizmoPart,
  ObliqueSliceGizmoRenderLayer,
} from "#src/layer/oblique_slice/gizmo.js";
import { SlabSliceView } from "#src/layer/oblique_slice/slab_slice_view.js";
import {
  DisplayPose,
  NavigationState,
  OrientationState,
  Position,
  TrackableCrossSectionZoom,
  TrackableDepthRange,
} from "#src/navigation_state.js";
import type { PerspectivePanel } from "#src/perspective_view/panel.js";
import { PerspectiveViewRenderLayer } from "#src/perspective_view/render_layer.js";
import type { ProjectionParameters } from "#src/projection_parameters.js";
import { WatchableValue } from "#src/trackable_value.js";
import { arraysEqual } from "#src/util/array.js";
import type { Borrowed } from "#src/util/disposable.js";
import { quat, vec3 } from "#src/util/geom.js";
import { NullarySignal } from "#src/util/signal.js";

const MAX_SLICE_VIEW_PIXELS = 4096;
const OFFSCREEN_SLICE_VIEW_PIXELS = 256;

function onScreenPixelSize(
  projection: ProjectionParameters,
  point: vec3,
  u: vec3,
  v: vec3,
): number | undefined {
  const { viewProjectionMat: m, width, height } = projection;
  if (width === 0 || height === 0) return undefined;
  const toScreen = (p: vec3, out: number[]) => {
    const w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
    if (w <= 0) return false;
    out[0] =
      (((m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12]) / w) * width) / 2;
    out[1] =
      (((m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13]) / w) * height) / 2;
    return true;
  };
  const a = [0, 0];
  const b = [0, 0];
  const step = vec3.create();
  if (!toScreen(point, a)) return undefined;
  let pixelsPerUnit = 0;
  for (const axis of [u, v]) {
    if (!toScreen(vec3.add(step, point, axis), b)) continue;
    pixelsPerUnit = Math.max(
      pixelsPerUnit,
      Math.hypot(b[0] - a[0], b[1] - a[1]),
    );
  }
  if (pixelsPerUnit === 0) return undefined;
  return 2 ** Math.floor(Math.log2(1 / pixelsPerUnit));
}

// Keeps a slicer view's slab and depth range in step with the slicer's
// thickness and projection. Returns the unsubscriber.
export function bindSlab(
  slicer: ObliqueSliceUserLayer,
  sliceView: SlabSliceView,
  depthRange: TrackableDepthRange,
) {
  const update = () => {
    const halfThickness = slicer.voxelRange.value;
    const projection = slicer.projection.value;
    depthRange.value = Math.max(1, halfThickness);
    sliceView.setSlab(
      halfThickness > 0 && projection !== ObliqueSliceProjection.NONE
        ? {
            mode: projection === ObliqueSliceProjection.MIN ? "min" : "max",
            halfThickness,
          }
        : undefined,
    );
  };
  update();
  const unsubscribes = [
    slicer.voxelRange.changed.add(update),
    slicer.projection.changed.add(update),
  ];
  return () => unsubscribes.forEach((unsubscribe) => unsubscribe());
}

class ObliqueSliceRenderLayer extends PerspectiveViewRenderLayer {
  constructor(
    public slicer: ObliqueSliceUserLayer,
    private gizmo: ObliqueSliceGizmoRenderLayer,
  ) {
    super();
  }

  attach(attachment: VisibleLayerInfo<PerspectivePanel>) {
    const panel = attachment.view;
    const parent = panel.navigationState;
    const { slicer } = this;
    const displayInfo = parent.pose.displayDimensionRenderInfo;
    const position = new Position(parent.coordinateSpace);
    const orientation = new OrientationState();
    const zoom = new TrackableCrossSectionZoom(displayInfo.addRef());
    // In slab mode the SliceView's orthographic camera spans the slab.
    const depthRange = new TrackableDepthRange(1, displayInfo);
    const navigationState = new NavigationState(
      new DisplayPose(position, displayInfo.addRef(), orientation),
      zoom,
      depthRange,
    );
    const sliceView = new SlabSliceView(
      slicer.manager.chunkManager,
      panel.viewer.layerManager,
      navigationState,
      panel.viewer.wireFrame,
    );
    const clipBounds = { lower: vec3.create(), upper: vec3.create() };
    sliceView.clipBounds = clipBounds;
    const updatePickTarget = () => {
      sliceView.pickTarget = slicer.selected.value
        ? { renderLayer: this.gizmo, part: GizmoPart.PLANE }
        : undefined;
    };
    updatePickTarget();
    attachment.registerDisposer(slicer.selected.changed.add(updatePickTarget));

    attachment.registerDisposer(bindSlab(slicer, sliceView, depthRange));

    const update = () => {
      const frame = slicerFrame(
        {
          position: slicer.position.value,
          orientation: slicer.orientation.value,
        },
        parent,
      );
      if (frame === undefined) return;
      vec3.copy(clipBounds.lower, frame.lower);
      vec3.copy(clipBounds.upper, frame.upper);

      let uMin = 0;
      let uMax = 0;
      let vMin = 0;
      let vMax = 0;
      const offset = vec3.create();
      capPolygon(frame, 0).forEach((p, i) => {
        vec3.subtract(offset, p, frame.center);
        const su = vec3.dot(frame.u, offset);
        const sv = vec3.dot(frame.v, offset);
        uMin = i === 0 ? su : Math.min(uMin, su);
        uMax = i === 0 ? su : Math.max(uMax, su);
        vMin = i === 0 ? sv : Math.min(vMin, sv);
        vMax = i === 0 ? sv : Math.max(vMax, sv);
      });

      const center = vec3.scaleAndAdd(
        vec3.create(),
        frame.center,
        frame.u,
        (uMin + uMax) / 2,
      );
      vec3.scaleAndAdd(center, center, frame.v, (vMin + vMax) / 2);
      const { global } = frame;
      for (let i = 0; i < 3; ++i) global[frame.displayDims[i]] = center[i];
      if (!arraysEqual(position.value, global)) position.value = global;
      if (!quat.exactEquals(orientation.orientation, frame.rotation)) {
        quat.copy(orientation.orientation, frame.rotation);
        orientation.changed.dispatch();
      }

      const width = uMax - uMin;
      const height = vMax - vMin;
      const extent = Math.max(width, height);
      const projection = panel.projectionParameters.value;
      const onScreen = onScreenPixelSize(
        projection,
        frame.center,
        frame.u,
        frame.v,
      );
      const maxPixels = Math.min(
        MAX_SLICE_VIEW_PIXELS,
        Math.max(
          OFFSCREEN_SLICE_VIEW_PIXELS,
          projection.width,
          projection.height,
        ),
      );
      const pixelSize = Math.max(
        onScreen ?? extent / OFFSCREEN_SLICE_VIEW_PIXELS,
        1,
        extent / maxPixels,
      );
      zoom.value = pixelSize;
      const pixelWidth = Math.max(1, Math.ceil(width / pixelSize));
      const pixelHeight = Math.max(1, Math.ceil(height / pixelSize));
      sliceView.projectionParameters.setViewport({
        width: pixelWidth,
        height: pixelHeight,
        logicalWidth: pixelWidth,
        logicalHeight: pixelHeight,
        visibleLeftFraction: 0,
        visibleTopFraction: 0,
        visibleWidthFraction: 1,
        visibleHeightFraction: 1,
      });
    };
    update();
    let parentOther = Float32Array.from(parent.position.value);
    attachment.registerDisposer(
      parent.position.changed.add(() => {
        const coordinates = parent.position.value;
        const { names } = parent.coordinateSpace.value;
        const moved =
          coordinates.length !== parentOther.length ||
          coordinates.some(
            (x, i) => !SPATIAL_NAMES.includes(names[i]) && x !== parentOther[i],
          );
        parentOther = Float32Array.from(coordinates);
        if (moved) update();
      }),
    );
    for (const signal of [
      slicer.position.changed,
      slicer.orientation.changed,
      parent.coordinateSpace.changed,
      displayInfo.changed,
      panel.projectionParameters.changed,
    ]) {
      attachment.registerDisposer(signal.add(update));
    }
    panel.sliceViews.set(sliceView, true);
    attachment.registerDisposer(() => panel.sliceViews.delete(sliceView));
  }
}

export class ObliqueSliceUserLayer extends UserLayer {
  position = new WatchableValue<number[]>([0, 0, 0]);
  orientation = new WatchableValue<number[]>([0, 0, 0, 1]);
  voxelRange = new WatchableValue<number>(0);
  projection = new WatchableValue<ObliqueSliceProjection>(
    ObliqueSliceProjection.MAX,
  );
  selected = new WatchableValue<boolean>(false);
  // Fires when a gizmo drag ends, so the app can save the new pose.
  committed = new NullarySignal();
  // While locked the gizmo won't drag; trying fires editRefused instead.
  locked = new WatchableValue<boolean>(false);
  editRefused = new NullarySignal();

  constructor(managedLayer: Borrowed<ManagedUserLayer>) {
    super(managedLayer);
    const gizmo = new ObliqueSliceGizmoRenderLayer(this);
    this.addRenderLayer(new ObliqueSliceRenderLayer(this, gizmo));
    this.addRenderLayer(gizmo);
  }

  static type = "oblique_slice";
  static typeAbbreviation = "obl";
}

registerLayerType(ObliqueSliceUserLayer);
