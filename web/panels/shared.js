// Shared by the Grow and Hourglass panels: colours, layout, previews and the drawing clock.
export const C = {
  back: "#0b1020", card: "#111a31", line: "#293854", track: "#18223c", text: "#dce6ff", soft: "#a9bad8", muted: "#8ea3d8",
  native: "#4fe3ce", merged: "#7f93ff", pair: "#5fc3f0", face: "#ffd166", draft: "#ff9a6b", hot: "#ffffff",
};
export const still = () => window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
export const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
export const mix = (a, b, t) => a + (b - a) * t;
export const smooth = t => { t = clamp(t); return t * t * (3 - 2 * t); };
export const seconds = s => s == null ? "–" : s < 59.95 ? `${s.toFixed(1)} s` : `${Math.floor(Math.round(s) / 60)} min ${Math.round(s) % 60} s`;
export const element = (tag, css = "", text = "") => Object.assign(document.createElement(tag), { textContent: text, style: css });
export const alpha = (hex, a) => hex + Math.round(clamp(a) * 255).toString(16).padStart(2, "0");

export function shell(title, color) {
  const host = element("section", `background:${C.back};color:${C.text};border:1px solid ${C.line};border-radius:12px;padding:12px;box-sizing:border-box;font:12px system-ui;width:100%;height:100%;overflow:hidden`);
  const head = element("div", "display:flex;justify-content:space-between;gap:8px;white-space:nowrap");
  const status = element("span", `color:${C.muted};font-variant-numeric:tabular-nums`, "Waiting for a run");
  head.append(element("b", "", title), status);
  const track = element("div", `height:3px;background:${C.track};border-radius:2px;margin:7px 0 8px;overflow:hidden`);
  const bar = element("div", `height:100%;width:0;background:${color};transition:width .4s`);
  track.append(bar);
  const message = element("div", "font-size:14px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis");
  const note = element("div", `color:${C.soft};font-size:11px;line-height:15px;height:15px;margin:1px 0 8px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis`);
  host.append(head, track, message, note);
  return { host, status, bar, message, note };
}

export const card = (css = "") => element("div", `background:${C.card};border:1px solid ${C.line};border-radius:10px;box-sizing:border-box;${css}`);

export function canvas(height, css = "") {
  return element("canvas", `display:block;width:100%;height:${height}px;${css}`);
}

export function begin(view) {
  const W = view.clientWidth, H = view.clientHeight;
  if (!W || !H) return null;
  // The node can be zoomed in, so keep at least two pixels per unit.
  const dpr = Math.max(2, window.devicePixelRatio || 1);
  if (view.width !== Math.round(W * dpr) || view.height !== Math.round(H * dpr)) { view.width = Math.round(W * dpr); view.height = Math.round(H * dpr); }
  const ctx = view.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H); ctx.globalAlpha = 1;
  return { ctx, W, H };
}

export function label(ctx, text, x, y, color, { size = 10, weight = 400, align = "left" } = {}) {
  ctx.font = `${weight} ${size}px system-ui`; ctx.textAlign = align; ctx.textBaseline = "middle"; ctx.fillStyle = color; ctx.fillText(text, x, y);
}

export function box(ctx, x, y, w, h, r) { ctx.beginPath(); ctx.roundRect(x, y, w, h, r); }

// A strip of small frames sent by the server.
export function film(picture, ready) {
  const image = new Image();
  image.onload = ready;
  image.src = picture.image;
  return { ...picture, image };
}
export function drawFilm(ctx, strip, time, x, y, w, h) {
  if (!strip?.image.complete || !strip.image.naturalWidth) return false;
  const frame = frameAt(strip.frames, time);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(strip.image, frame * strip.width, 0, strip.width, strip.height, x, y, w, h);
  return true;
}
// Forward and back, so the loop has no jump.
export function frameAt(count, time) {
  if (count < 2 || still()) return 0;
  const at = Math.floor(time / 220) % (2 * count - 2);
  return at < count ? at : 2 * count - 2 - at;
}

// Draws only while something moves: during a run, during a transition or with the pointer over the panel.
export function clock(host, draw, busy) {
  let raf = 0, last = 0, hover = false, alive = true, on = true, dirty = true;
  const tick = now => {
    raf = 0;
    if (!alive || !on) return;
    const moving = dirty || hover || busy();
    if (now - last >= 40 && host.isConnected && !document.hidden) {
      last = now;
      if (moving && draw(now) !== false) dirty = false;
    }
    if (moving || dirty) raf = requestAnimationFrame(tick);
  };
  const wake = () => { dirty = true; if (!raf && alive && on) raf = requestAnimationFrame(tick); };
  host.addEventListener("pointerenter", () => { hover = true; wake(); });
  host.addEventListener("pointerleave", () => { hover = false; wake(); });
  const size = new ResizeObserver(wake);
  const seen = () => { if (!document.hidden) wake(); };
  return {
    wake,
    show(value) { on = value; if (on) wake(); else { cancelAnimationFrame(raf); raf = 0; } },
    stop() { alive = false; cancelAnimationFrame(raf); raf = 0; size.disconnect(); document.removeEventListener("visibilitychange", seen); },
    // Undo and subgraphs can put a removed node back.
    start() { alive = true; size.observe(host); document.addEventListener("visibilitychange", seen); wake(); },
  };
}
