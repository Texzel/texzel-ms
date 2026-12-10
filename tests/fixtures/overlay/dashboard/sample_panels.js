/* The sample overlay's page plugin: a Renderer workload tab for the outside image renderer (served in /plugins.js). */
"use strict";
(window.DASH_PLUGINS = window.DASH_PLUGINS || []).push({
  tabs: [["renderer", "Renderer", "", ["renderer"], "Workloads"]],
  workloads: { renderer: { title: "Renderer", kind: "render", model: (m, g) => g === "render", svc: /imagegen|render-bot/ } },
  icons: { renderer: ["M2.5 3.5h11v9h-11z", "M2.5 10l3-3 3 3 2-2 3 3"] },
  kindOfGroup: { render: "render", batch: "lease" },
  modelKinds: { "batch-": "lease" },
  sections(id, T, h, K) {
    if (id !== "renderer" || !T.renderer) return [];
    return [K.section("Renderer", [K.kv([["Model", T.renderer.render.model_state], ["Requests in flight", T.renderer.inflight]])])];
  },
});
