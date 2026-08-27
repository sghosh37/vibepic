// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

// Polls a background job's progress endpoint (the {status, total, done,
// current, remaining_s} shape shared by /api/library/export/progress and
// /api/export/progress) until it leaves "running", calling onUpdate after
// every poll so the caller can render a live progress bar + ETA.
import { post } from "./api.js";

export function pollJob(progressUrl, onUpdate, intervalMs = 400) {
  return new Promise((resolve, reject) => {
    const tick = async () => {
      let job;
      try {
        ({ job } = await post(progressUrl));
      } catch (e) {
        reject(e);
        return;
      }
      if (!job) {
        reject(new Error("Job disappeared unexpectedly"));
        return;
      }
      onUpdate(job);
      if (job.status === "running") {
        setTimeout(tick, intervalMs);
      } else if (job.status === "error") {
        reject(new Error(job.message || "Job failed"));
      } else {
        resolve(job);
      }
    };
    tick();
  });
}

// remaining_s is null until the backend has enough progress to extrapolate
// from (see _job_with_eta in state.py) - callers show no ETA text for that.
export function formatEta(remainingS) {
  if (remainingS === null || remainingS === undefined) return "";
  if (remainingS < 1) return "almost done";
  if (remainingS < 60) return `~${Math.ceil(remainingS)}s left`;
  const minutes = Math.floor(remainingS / 60);
  const seconds = Math.round(remainingS % 60);
  return `~${minutes}m ${seconds}s left`;
}
