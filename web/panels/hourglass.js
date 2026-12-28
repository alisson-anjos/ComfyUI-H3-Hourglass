import { C, alpha, begin, box, canvas, card, clamp, clock, drawFilm, element, film, frameAt, label, mix, seconds, shell, smooth, still } from "./shared.js";

export const HOURGLASS_HEIGHT = 456;
const BLOCKS = 50, CELLS = 84;
const count = n => Math.round(n).toLocaleString("en-US");

// What the current settings will do, before the first run.
export function planOf(values, total = BLOCKS) {
  const first = Number(values.first_blocks ?? 6), last = Number(values.last_blocks ?? 14), faces = Number(values.face_percent ?? 0);
  const start = Number(values.adaptive_percent ?? 0);
  const dynamic = values.dynamic && !values.early_exit;
  const budget = dynamic ? clamp(start || 20, Number(values.min_preserve), Number(values.max_preserve)) : start;
  const kept = Math.max(budget, budget ? 0 : Math.min(100, faces + Number(values.detail_percent ?? 0))) / 100;
  const trades = budget && values.hierarchical ? Math.min(kept / 2, Math.max(0, kept - faces / 100), (1 - kept) / 2) : 0;
  const native = kept - trades, face = Math.min(native, faces / 100), pair = 3 * trades;
  const begin = first + Number(values.preserve_audio ?? 0), stop = total - last - 1;
  return { total, begin, stop, merging: begin <= stop, ratio: (1 + 3 * kept) / 4, share: [Math.max(0, 1 - native - pair), pair, native - face, face] };
}

export function createHourglass() {
  const ui = shell("Hourglass · Token flow", C.native);
  const flowCard = card("padding:0;overflow:hidden"), flow = canvas(158);
  flowCard.append(flow);
  const mapCard = card("margin-top:8px;padding:8px;display:grid;grid-template-columns:minmax(0,1.12fr) minmax(0,1fr);gap:10px");
  const picture = canvas(124, "border-radius:6px;background:#0b1020");
  const side = element("div", "display:flex;flex-direction:column;justify-content:space-between;min-width:0;transition:opacity .4s");
  const rows = [["Faces", C.face, 3, "Four tokens per cell, because the model seems to draw a small face there."],
                ["Detail and motion", C.native, 2, "Four tokens per cell, because the area is busy or changes over time."],
                ["Half merged", C.pair, 1, "Two tokens per cell."],
                ["Merged", C.merged, 0, "One token per cell. It carries what the four tokens have in common."]].map(([name, color, kind, help]) => {
    const row = element("div", "font-size:11px;line-height:14px"), top = element("div", "display:flex;justify-content:space-between;white-space:nowrap");
    const value = element("b", "font-variant-numeric:tabular-nums", "–"), name_ = element("span", `color:${C.text}`);
    name_.append(element("span", `display:inline-block;width:7px;height:7px;border-radius:2px;margin-right:6px;background:${color}`), name);
    const track = element("div", `height:4px;border-radius:2px;background:${C.track};margin-top:2px;overflow:hidden`), fill = element("div", `height:100%;width:0;background:${color};transition:width .5s`);
    track.append(fill); top.append(name_, value); row.append(top, track); row.title = help; side.append(row);
    return { kind, value, fill };
  });
  mapCard.append(picture, side);
  const cells = element("div", "display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;margin-top:8px");
  const fact = (name, help) => {
    const c = element("div", `background:${C.card};border-radius:8px;padding:5px 9px;white-space:nowrap;overflow:hidden`), v = element("div", "font-size:14px;font-weight:600;color:#fff;font-variant-numeric:tabular-nums", "–");
    c.title = help; c.append(element("div", `color:${C.muted};font-size:10px`, name), v); cells.append(c);
    return v;
  };
  const tokensFact = fact("Tokens in the middle", "Video tokens that the middle blocks work on, compared with native H3.");
  const mergedFact = fact("Merged step", "Average time of one model pass with merged tokens, without the first one, which also loads the model.");
  const nativeFact = fact("Full step, same size", "Average time of one model pass with every token native, at the same resolution. It appears when the run has such a step.");
  ui.host.append(flowCard, mapCard, cells);

  let plan = planOf({}), run = null, block = -1, head = -1, ratio = plan.ratio, target = plan.ratio, last = 0, strip = null, map = null, times = [], tokens = null, flash = 0;
  const running = () => run?.running;

  function shares(share) { for (const r of rows) { r.value.textContent = `${(100 * share[r.kind]).toFixed(share[r.kind] < .1 ? 1 : 0)}%`; r.fill.style.width = `${100 * share[r.kind]}%`; } }
  function facts() {
    tokensFact.textContent = `${tokens ? "" : "~"}${Math.round(100 * (tokens ? tokens.kept / tokens.fine : plan.ratio))}%`;
    const size = tokens?.fine;  // compare only steps of the size that was merged
    const mean = merging => {
      const all = times.filter(t => t.merging === merging && t.tokens === size), later = all.filter(t => !t.first), use = later.length ? later : all;
      return use.length ? seconds(use.reduce((a, t) => a + t.seconds, 0) / use.length) : "–";
    };
    mergedFact.textContent = mean(true); nativeFact.textContent = mean(false);
  }
  function words() {
    const name = i => `block ${i}`;
    if (!run) {
      ui.status.textContent = "Waiting for a run";
      ui.message.textContent = plan.merging ? `Middle blocks will use ~${Math.round(100 * plan.ratio)}% of tokens` : "Every block is native with these settings";
      ui.note.textContent = plan.merging ? `Merges at ${name(plan.begin)}, back to full detail after ${name(plan.stop)}` : "Lower first_blocks or last_blocks to merge";
      return;
    }
    const step = run.step ? `Step ${run.step} of ${run.steps}` : "Running";
    ui.status.textContent = run.running ? `${step} · Block ${Math.max(0, block) + 1} of ${run.total}` : run.done ? "✓ Finished" : `${step} done`;
    if (run.done) ui.message.textContent = tokens ? `The middle blocks used ${(100 * tokens.kept / tokens.fine).toFixed(0)}% of the tokens` : "Every step was native";
    else if (!run.merging) ui.message.textContent = "Full detail step: nothing is merged";
    else if (block < run.begin) ui.message.textContent = "Reading the fine detail";
    else if (block < run.stop) ui.message.textContent = tokens ? `Working on ${count(tokens.kept)} of ${count(tokens.fine)} tokens` : "Working on fewer tokens";
    else ui.message.textContent = "Redrawing with every token";
    ui.note.textContent = run.merging || run.done ? "4 tokens join into 1, then each one gets its own detail back" : "Grow draft, final native step or outside the sigma limits";
    side.style.opacity = run.merging || (run.done && tokens) ? 1 : .35;
    ui.bar.style.width = `${100 * (run.step ? (run.step - 1 + (block + 1) / run.total) / run.steps : (block + 1) / run.total)}%`;
  }

  // One group per 2x2 cell. Its four dots share a lane; how many are left in the middle depends on its kind.
  // Six lanes with uneven spacing: scattered, but without piles.
  const noise = (i, k) => { const v = Math.sin(i * 127.1 + k * 311.7) * 43758.5453; return v - Math.floor(v); };
  const groups = Array.from({ length: CELLS }, (_, i) => ({ lane: ((i % 6) + .5) / 3 - 1 + (noise(i, 1) - .5) * .12, phase: (Math.floor(i / 6) + (i % 6) * .37 + noise(i, 2) * .7) / (CELLS / 6) % 1, pick: (i * .618034) % 1 }));
  const kindOf = (pick, share) => { let sum = 0; for (const k of [3, 2, 1, 0]) { sum += share[k]; if (pick < sum) return k; } return 0; };

  function drawFlow(now) {
    const area = begin(flow);
    if (!area) return false;
    const { ctx, W, H } = area, p = run ?? plan, total = p.total, L = 14, R = W - 14, mid = 78, full = 46;
    const X = b => L + (R - L) * clamp(b / total);
    const a = p.merging ? p.begin : p.begin, z = p.stop + 1, soft = 2.2;
    const inside = b => smooth((b - a + soft / 2) / soft) * (1 - smooth((b - z + soft / 2) / soft));
    const half = b => full * mix(1, ratio, inside(b));
    const outline = (from, to) => {
      ctx.beginPath();
      for (let i = 0; i <= 100; i++) { const b = mix(from, to, i / 100); ctx[i ? "lineTo" : "moveTo"](X(b), mid - half(b)); }
      for (let i = 100; i >= 0; i--) { const b = mix(from, to, i / 100); ctx.lineTo(X(b), mid + half(b)); }
      ctx.closePath();
    };
    const narrow = clamp((1 - ratio) / .4);
    const tint = strength => {
      const g = ctx.createLinearGradient(L, 0, R, 0), middle = narrow > .5 ? C.merged : C.native;
      for (const [b, c] of [[0, C.native], [a - 1, C.native], [a + 1.5, middle], [z - 1.5, middle], [z + 1, C.native], [total, C.native]]) g.addColorStop(clamp(b / total), alpha(c, strength));
      return g;
    };
    // Native size, for comparison.
    ctx.setLineDash([3, 4]); ctx.strokeStyle = alpha(C.muted, .35); ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(L, mid - full); ctx.lineTo(R, mid - full); ctx.moveTo(L, mid + full); ctx.lineTo(R, mid + full); ctx.stroke(); ctx.setLineDash([]);
    outline(0, total); ctx.fillStyle = tint(.1); ctx.fill(); ctx.strokeStyle = tint(run ? .45 : .7); ctx.lineWidth = 1.2; ctx.stroke();
    const reach = run ? (run.running ? head + 1 : total) : total;
    if (run && reach > 0) {
      outline(0, reach); ctx.fillStyle = tint(.2); ctx.fill();
      ctx.save(); ctx.shadowColor = C.native; ctx.shadowBlur = 8; ctx.strokeStyle = tint(.95); ctx.lineWidth = 1.4;
      for (const side of [-1, 1]) { ctx.beginPath(); for (let i = 0; i <= 100; i++) { const b = reach * i / 100; ctx[i ? "lineTo" : "moveTo"](X(b), mid + side * half(b)); } ctx.stroke(); }
      ctx.restore();
    }
    // Tokens.
    const share = map?.share ?? plan.share, time = still() ? 0 : now / 9000;
    for (const g of groups) {
      const b = ((g.phase + time) % 1) * total, k = kindOf(g.pick, share), near = narrow > .02 ? inside(b) : 0;
      const x = X(b), y = mid + g.lane * Math.max(0, half(b) - 6), lit = run ? (b <= reach ? 1 : .22) : .6;
      const edge = clamp(Math.min(b, total - b) / 2);
      const joined = k === 0 ? near : 0, paired = k === 1 ? near : 0, gap = 2.9;
      const color = k === 3 ? (near > .4 ? C.face : C.native) : k === 2 || near < .5 ? C.native : k === 1 ? C.pair : C.merged;
      ctx.globalAlpha = lit * edge; ctx.fillStyle = color;
      for (const [dx, dy] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) {
        ctx.beginPath();
        ctx.arc(x + dx * gap * (1 - joined) * (1 - paired), y + dy * gap * (1 - joined), 1.35 + joined * 1.35 + paired * .55, 0, 7);
        ctx.fill();
      }
    }
    ctx.globalAlpha = 1;
    // Block that runs now.
    if (run?.running && head >= 0) {
      const x = X(head + 1), h = half(head + 1) + 5, glow = ctx.createLinearGradient(x - 26, 0, x, 0);
      glow.addColorStop(0, alpha(C.hot, 0)); glow.addColorStop(1, alpha(C.hot, .22));
      ctx.fillStyle = glow; ctx.fillRect(x - 26, mid - h, 26, 2 * h); ctx.fillStyle = C.hot; ctx.fillRect(x - .75, mid - h, 1.5, 2 * h);
    }
    // Names above, block numbers below.
    const xa = X(a), xz = X(z);
    if (narrow > .3) {
      const put = (text, from, to, color) => { ctx.font = "600 10px system-ui"; if (ctx.measureText(text).width < to - from) label(ctx, text, (from + to) / 2, 17, color, { weight: 600, align: "center" }); };
      put(xa - L > 62 ? "Read detail" : "Read", 0, xa + 8, C.native); put("Work on fewer tokens", xa, xz, C.merged); put("Redraw detail", xz - 4, W, C.native);
      label(ctx, tokens && run ? `${count(tokens.kept)} tokens` : `~${Math.round(100 * plan.ratio)}% of the tokens`, (xa + xz) / 2, 46, C.text, { align: "center" });
    } else label(ctx, "Every block sees every token", W / 2, 17, C.native, { weight: 600, align: "center" });
    if (narrow > .3) {
      ctx.strokeStyle = alpha(C.muted, .5); ctx.lineWidth = 1;
      for (const x of [xa, xz]) { ctx.beginPath(); ctx.moveTo(x, mid + full + 3); ctx.lineTo(x, mid + full + 9); ctx.stroke(); }
      if (xa - L > 24) label(ctx, `B${a}`, xa, 142, C.muted, { align: "center" });
      if (R - xz > 24) label(ctx, `B${z}`, xz, 142, C.muted, { align: "center" });
    }
    label(ctx, "B0", L, 142, C.muted); label(ctx, `B${total - 1}`, R, 142, C.muted, { align: "right" });
  }

  function drawMap(now) {
    const area = begin(picture);
    if (!area) return false;
    const { ctx, W, H } = area, ready = strip?.image.naturalWidth;
    if (!ready && !map) {
      // Example of one frame, so the idea is clear before the first run.
      const n = 12, m = 8, s = Math.min(W / n, H / m), x0 = (W - n * s) / 2, y0 = (H - m * s) / 2;
      for (let r = 0; r < m; r++) for (let c = 0; c < n; c++) {
        const d = Math.hypot(c - 5.5, (r - 3) * 1.1), k = d < 1.3 && plan.share[3] > 0 ? 3 : d < 2.3 && plan.share[2] + plan.share[3] > 0 ? 2 : d < 3.4 && plan.share[1] > 0 ? 1 : 0;
        cell(ctx, x0 + c * s, y0 + r * s, s, plan.merging ? k : 2, .55, true);
      }
      return;
    }
    const wide = ready ? strip.width / strip.height : map.cols / map.rows, w = Math.min(W, H * wide), h = w / wide, x = (W - w) / 2, y = (H - h) / 2;
    drawFilm(ctx, strip, now, x, y, w, h);
    if (map && (run?.merging || run?.done)) {
      const f = frameAt(map.frames, now), size = w / map.cols, at = f * map.rows * map.cols, shown = run.done ? 1 : smooth((now - flash) / 700);
      ctx.fillStyle = alpha(C.back, .5 * shown);
      for (let i = 0; i < map.rows * map.cols; i++) if (map.data[at + i] === 0) ctx.fillRect(x + i % map.cols * size, y + Math.floor(i / map.cols) * size, size + .3, size + .3);
      for (let i = 0; i < map.rows * map.cols; i++) if (map.data[at + i]) cell(ctx, x + i % map.cols * size, y + Math.floor(i / map.cols) * size, size, map.data[at + i], shown, false);
    }
  }
  function cell(ctx, x, y, s, kind, strength, all) {
    const color = [C.merged, C.pair, C.native, C.face][kind], g = Math.min(.6, s * .06);
    ctx.globalAlpha = strength; ctx.fillStyle = alpha(color, all ? .16 : kind === 1 ? .1 : .22); ctx.fillRect(x + g, y + g, s - 2 * g, s - 2 * g);
    if (kind || all) {
      ctx.strokeStyle = alpha(color, kind === 1 ? .55 : .95); ctx.lineWidth = Math.min(1, s * .09);
      ctx.beginPath(); ctx.rect(x + g, y + g, s - 2 * g, s - 2 * g);
      if (kind >= 1 && s > 7) { ctx.moveTo(x + s / 2, y + g); ctx.lineTo(x + s / 2, y + s - g); }
      if (kind >= 2 && s > 7) { ctx.moveTo(x + g, y + s / 2); ctx.lineTo(x + s - g, y + s / 2); }
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }

  const ticker = clock(ui.host, now => {
    const dt = Math.min(100, now - last); last = now;
    ratio = still() ? target : mix(ratio, target, 1 - Math.exp(-dt / 260));
    if (Math.abs(ratio - target) < .002) ratio = target;
    // Reports arrive every few blocks: glide between them.
    head = head > block ? block : still() ? block : mix(head, block, 1 - Math.exp(-dt / 350));
    const a = drawFlow(now), b = drawMap(now);
    return a !== false && b !== false;
  }, () => running() || ratio !== target);

  function refresh() { words(); facts(); ticker.wake(); }
  return {
    host: ui.host, clock: ticker,
    plan(values) { plan = planOf(values); if (!run) { target = plan.merging ? plan.ratio : 1; shares(plan.merging ? plan.share : [0, 0, 1, 0]); refresh(); } },
    reset() { if (run?.running) { run.running = false; run.done = false; ui.status.textContent = "Stopped"; ticker.wake(); } },
    receive(d) {
      if (d.stage === "Starting") {
        if (!run || run.done || !d.step || d.step < run.step || !run.step) { if (!d.step || d.step === 1 || !run || d.step < run.step) { times = []; tokens = null; map = null; strip = null; } }
        run = { running: true, total: d.total, begin: d.begin ?? plan.begin, stop: d.stop ?? plan.stop, merging: d.merging ?? plan.merging, step: d.step, steps: d.steps };
        block = head = -1; target = run.merging ? (tokens ? tokens.kept / tokens.fine : plan.ratio) : 1;
      } else if (!run) return;
      else if (d.stage === "Complete") {
        block = d.total - 1; run.running = false; run.done = run.step ? run.step === run.steps : false;
        if (run.done && tokens) target = tokens.kept / tokens.fine;
        if (d.seconds != null) times.push({ seconds: d.seconds, merging: d.merging, tokens: d.tokens, first: !times.length });
        if (d.picture) strip = film(d.picture, ticker.wake);
      } else {
        block = Math.max(block, d.block);
        if (d.fine) { tokens = { fine: d.fine, kept: d.kept }; target = d.kept / d.fine; }
        if (d.map) { map = { ...d.map, data: Uint8Array.from(atob(d.map.cells), c => c.charCodeAt(0)) }; flash = performance.now(); shares(map.share); }
        if (d.stage === "Early exit") target = 1;
      }
      refresh();
    },
  };
}
