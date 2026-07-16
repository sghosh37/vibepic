// Entry point for the Masks family (Lasso, Linear Gradient now; Radial/
// Brush in later phases). Importing this file is what runs each shape
// module's own top-level registration calls (registerMaskBorderRenderer,
// registerMaskTool/registerDragTool, addEventListener) - none of that
// would run without these imports, plus panel.js's registerPanelRefresh().
// Re-exports what develop/index.js needs so it only ever imports from this
// one file, never reaching into masks/overlay.js, masks/tools.js, or any
// shape module directly - mirrors the one-directional-import rule the
// rest of Develop's panels already follow.
import "./panel.js";
import "./lasso.js";
import "./gradient.js";

export { reprojectActiveMaskBorder, setActiveMask } from "./overlay.js";
export { isDraggingSelection, trackLassoMouseMove } from "./lasso.js";
export {
  activeMaskTool, isDraggingMaskShape,
  startMaskShapeDrag, trackMaskShapeMouseMove, finishMaskShapeDrag,
} from "./tools.js";
