// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

// Shared "finish drawing, save the op" step for every mask shape - each
// shape module calls this once it has valid shape params (after its own
// degenerate-gesture guard has passed), keeping the add_op/applyState/
// set-as-active sequence in one place instead of duplicated per shape.
import { applyState } from "../state.js";
import { post } from "../../../core/api.js";
import { setActiveMask } from "./overlay.js";

export async function commitMaskOp(type, params, sourceCommand) {
  const data = await post("/api/op/add", { type, params, source_command: sourceCommand });
  applyState(data);
  const newOp = data.ops[data.ops.length - 1]; // add_op always appends
  setActiveMask(newOp && newOp.type === type ? newOp.id : null);
  return data;
}
