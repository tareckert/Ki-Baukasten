// Kleine, abhängigkeitsfreie Liniendiagramme (SVG).
import { h, svg, fmtNum, clear } from "./util.js";

const COLORS = ["#6ea0ff", "#3fc58e", "#e6ae3c", "#f06a61", "#a98bff", "#4cc9d8", "#ef8bd0", "#9bd14f"];

export function lineChart(root, series, { width = 720, height = 260, xLabel = "Schritt", logY = false } = {}) {
  clear(root);
  const pts = series.flatMap((s) => s.points);
  if (!pts.length) { root.append(h("div", { class: "empty", text: "Noch keine Messwerte." })); return; }
  const pad = { l: 52, r: 18, t: 12, b: 42 };
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => (logY ? Math.log10(Math.max(p[1], 1e-12)) : p[1]));
  let x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  if (x0 === x1) x1 = x0 + 1;
  if (y0 === y1) { y0 -= 0.5; y1 += 0.5; }
  const dy = (y1 - y0) * 0.06; y0 -= dy; y1 += dy;
  const sx = (x) => pad.l + ((x - x0) / (x1 - x0)) * (width - pad.l - pad.r);
  const sy = (y) => height - pad.b - (((logY ? Math.log10(Math.max(y, 1e-12)) : y) - y0) / (y1 - y0)) * (height - pad.t - pad.b);
  const g = svg("svg", { class: "chart", viewBox: `0 0 ${width} ${height}`, preserveAspectRatio: "none", role: "img", "aria-label": "Diagramm der Messwerte" });
  for (let i = 0; i <= 4; i++) {
    const yv = y0 + ((y1 - y0) * i) / 4, y = height - pad.b - (i / 4) * (height - pad.t - pad.b);
    g.append(svg("line", { x1: pad.l, x2: width - pad.r, y1: y, y2: y, stroke: "var(--border)", "stroke-width": 1 }),
      svg("text", { x: pad.l - 7, y: y + 4, "text-anchor": "end" }, fmtNum(logY ? 10 ** yv : yv, 3)));
  }
  for (let i = 0; i <= 4; i++) {
    const xv = x0 + ((x1 - x0) * i) / 4;
    g.append(svg("text", { x: sx(xv), y: height - 24, "text-anchor": "middle" }, fmtNum(Math.round(xv))));
  }
  g.append(svg("text", { x: (pad.l + width - pad.r) / 2, y: height - 6, "text-anchor": "middle" }, xLabel));
  series.forEach((s, i) => {
    if (!s.points.length) return;
    const color = s.color || COLORS[i % COLORS.length];
    const d = s.points.map((p, j) => `${j ? "L" : "M"}${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join(" ");
    g.append(svg("path", { d, fill: "none", stroke: color, "stroke-width": 2.2, "stroke-linejoin": "round", "stroke-linecap": "round", "vector-effect": "non-scaling-stroke" }));
    const last = s.points[s.points.length - 1];
    g.append(svg("circle", { cx: sx(last[0]), cy: sy(last[1]), r: 3.6, fill: color }));
  });
  root.append(g);
}
export { COLORS };
