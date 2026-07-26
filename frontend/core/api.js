// Copyright (C) 2026 Suman Ghosh
// SPDX-License-Identifier: GPL-3.0-only

export const API = "";

export async function post(path, body) {
  const res = await fetch(API + path, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "request failed");
  return data;
}

