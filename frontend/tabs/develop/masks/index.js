// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

// Entry point for the Masks family (Lasso, Linear Gradient, Radial now;
// Brush in a later phase). Importing this file is what runs each shape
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
import "./radial.js";
import "./range.js";

export { reprojectActiveMaskBorder, setActiveMask } from "./overlay.js";
export { isDraggingSelection, trackLassoMouseMove } from "./lasso.js";
export {
  activeMaskTool, isDraggingMaskShape,
  startMaskShapeDrag, trackMaskShapeMouseMove, finishMaskShapeDrag,
} from "./tools.js";
