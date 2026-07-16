// Entry point for the Masks family (Lasso now; Radial/Gradient/Brush in
// later phases). Importing this file is what runs each shape module's own
// top-level registerMaskBorderRenderer()/registerDrawInProgressCheck()/
// addEventListener() calls, plus panel.js's registerPanelRefresh() - none
// of that would run without these imports. Re-exports what
// develop/index.js needs so it only ever imports from this one file, never
// reaching into masks/overlay.js or masks/lasso.js directly - mirrors the
// one-directional-import rule the rest of Develop's panels already follow.
import "./panel.js";
import "./lasso.js";

export { isSelectingArea, isDraggingSelection, trackLassoMouseMove } from "./lasso.js";
export { reprojectActiveMaskBorder, setActiveMask } from "./overlay.js";
