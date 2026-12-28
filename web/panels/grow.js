import { C, alpha, begin, box, canvas, card, clamp, clock, drawFilm, element, film, label, mix, seconds, shell, smooth, still } from "./shared.js";

export const GROW_HEIGHT = 446;
const PRESETS = { "Hybrid 6": [1, .95, .9643, .923077, .857143, .705882, 0], "Balanced 4": [1, .95, .9643, .75, 0], "Hybrid 5": [1, .95, .9643, .857143, .705882, 0] };
const GROW_MS = 1300;

// Same rounding as the node. `steps` and `sigmas` are null when the connected node does not show them.
export function planOf(values, steps, sigmas) {
  const native = values.final_native !== false;
  if (values.mode === "Preset") {
    const schedule = [...(PRESETS[values.preset] ?? PRESETS["Hybrid 5"])];
    schedule[2] = Number(values.grow_sigma ?? schedule[2]);
    return { schedule, grow: 2, native: schedule.length - 1 - (native ? 1 : 0), scale: Number(values.scale ?? 2), known: true };
  }
  const n = sigmas ? sigmas.length - 1 : Math.max(2, steps ?? 8), shift = t => 12 * t / (1 + 11 * t);
  const schedule = sigmas ?? Array.from({ length: n + 1 }, (_, i) => shift(1 - i / n));
  let grow, end;
  if (values.mode === "Manual") {
    grow = clamp(Number(values.grow_step), 1, n - 1); end = native ? clamp(Number(values.native_steps), 0, n - grow) : 0;
  } else {
    end = native ? Math.min(n - 1, Math.floor(n * Number(values.native_end_percent) / 100 + .5)) : 0;
    const latest = Math.min(n - 1, n - end), part = Number(values.grow_percent) / 100;
    if (values.mode === "Auto") {
      const goal = schedule[0] + (schedule[n - 1] - schedule[0]) * part;
      grow = 1;
      for (let k = 2; k <= latest; k++) if (Math.abs(schedule[k] - goal) < Math.abs(schedule[grow] - goal)) grow = k;
    } else grow = clamp(Math.floor(n * part + .5), 1, latest);
  }
  return { schedule, grow, native: n - end, scale: Number(values.scale ?? 2), known: sigmas != null || steps != null };
}

export function createGrow() {
  const ui = shell("Grow · Resolution path", C.native);
  const stageCard = card("overflow:hidden"), stage = canvas(186);
  stageCard.append(stage);
  const pathCard = card("margin-top:8px;overflow:hidden"), path = canvas(104);
  pathCard.append(path);
  const cells = element("div", "display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:6px;margin-top:8px");
  const facts = [["Small draft", C.draft, "Average time of the steps at the small size. The very first step also loads the model, so it is left out when there are others."],
                 ["Growing", C.hot, "Time to enlarge the clean estimate and prepare the larger grid."],
                 ["Refining", C.merged, "Average time of the large steps. Token Hourglass can merge tokens here."],
                 ["Final native", C.native, "Average time of the last large steps, always with every token native."]].map(([name, color, help]) => {
    const c = element("div", `background:${C.card};border-radius:8px;padding:5px 8px;white-space:nowrap;overflow:hidden;border-top:2px solid ${color}`), v = element("div", "font-size:13px;font-weight:600;color:#fff;font-variant-numeric:tabular-nums", "–");
    c.title = help; c.append(element("div", `color:${C.muted};font-size:10px`, name), v); cells.append(c);
    return v;
  });
  ui.host.append(stageCard, pathCard, cells);

  let plan = planOf({ mode: "Preset", preset: "Hybrid 5" }), run = null, films = [], times = [], resize = null, grewAt = null, over = null, small = null, demo = 0;
  const current = () => run?.plan ?? plan, steps = () => current().schedule.length - 1;
  const kind = i => i < current().grow ? 0 : i >= current().native ? 2 : 1, colors = [C.draft, C.merged, C.native];
  // The large steps start after the enlargement, which is shown as soon as it begins.
  const large = () => run && run.step - 1 >= current().grow;

  function words() {
    const p = current(), counts = [p.grow, p.native - p.grow, steps() - p.native];
    if (!run) {
      ui.status.textContent = "Waiting for a run";
      ui.message.textContent = `Start small, grow ${p.scale}×, finish at full size`;
      ui.note.textContent = p.known ? `${counts[0]} small ${counts[0] === 1 ? "step" : "steps"}, then ${counts[1]} refining and ${counts[2]} final native` : "Connect sigmas from a scheduler to see the real steps";
      return;
    }
    ui.status.textContent = run.stopped ? "Stopped" : run.done ? "✓ Finished" : `Step ${run.step} of ${steps()}`;
    const from = small ? `${small[0]}×${small[1]}` : "", to = small ? `${small[0] * p.scale}×${small[1] * p.scale}` : "";
    const i = run.step - 1;
    [ui.message.textContent, ui.note.textContent] = run.done ? [`${to} ready to decode`, `Started at ${from} and grew once, after step ${p.grow}`]
      : run.growing ? [`Growing ${from} → ${to}`, "Enlarges the clean estimate and adds new noise for detail"]
      : kind(i) === 0 ? [`Drafting at ${from}`, "Composition and motion are decided here, with few tokens"]
      : kind(i) === 1 ? [`Refining at ${to}`, "Adds real detail at the final size"]
      : [`Final native ${steps() - p.native > 1 ? "steps" : "step"} at ${to}`, "Every token stays native for the last details"];
    ui.bar.style.width = `${100 * (run.done ? 1 : (run.finished) / steps())}%`;
    const mean = k => {
      const all = times.map((s, j) => [s, j]).filter(([s, j]) => s != null && kind(j) === k), later = all.filter(([, j]) => j > 0), use = later.length ? later : all;
      return use.length ? seconds(use.reduce((a, [s]) => a + s, 0) / use.length) : "–";
    };
    facts[0].textContent = mean(0); facts[1].textContent = seconds(resize); facts[2].textContent = mean(1); facts[3].textContent = mean(2);
  }

  function drawStage(now) {
    const area = begin(stage);
    if (!area) return false;
    const { ctx, W, H } = area, p = current(), ratio = small ? small[0] / small[1] : 16 / 9;
    const w1 = Math.min(W - 40, (H - 34) * ratio), h1 = w1 / ratio, cx = W / 2, cy = (H - 14) / 2 + 1;
    // Growth: 0 is the draft size, 1 the final size.
    let grown = over != null ? (over >= p.grow ? 1 : 0) : !run ? 0 : large() ? (grewAt == null || still() ? 1 : smooth((now - grewAt) / GROW_MS)) : 0;
    const w = w1 * mix(1 / p.scale, 1, grown), h = w / ratio, x = cx - w / 2, y = cy - h / 2;
    const at = over ?? (run ? Math.max(0, run.step - 1) : 0), color = colors[kind(at)];
    // Final size, always visible, so the small draft can be compared with it.
    ctx.setLineDash([4, 4]); ctx.strokeStyle = alpha(C.muted, .55 * (1 - grown)); ctx.lineWidth = 1; box(ctx, cx - w1 / 2, cy - h1 / 2, w1, h1, 5); ctx.stroke(); ctx.setLineDash([]);
    if (grown < 1) {
      ctx.strokeStyle = alpha(C.muted, .3 * (1 - grown)); ctx.beginPath();
      for (const [sx, sy] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) { ctx.moveTo(cx + sx * w / 2, cy + sy * h / 2); ctx.lineTo(cx + sx * w1 / 2, cy + sy * h1 / 2); }
      ctx.stroke();
    }
    ctx.save(); ctx.shadowColor = color; ctx.shadowBlur = 14; ctx.fillStyle = C.back; box(ctx, x, y, w, h, 4); ctx.fill(); ctx.restore();
    ctx.save(); box(ctx, x, y, w, h, 4); ctx.clip();
    let strip = null;
    for (let i = Math.min(at, films.length - 1); i >= 0 && !strip; i--) strip = films[i];
    const shown = drawFilm(ctx, strip, now, x, y, w, h);
    // Token grid: the same count per area on screen until it grows, then every token splits.
    const columns = 16, before = w / columns, lines = (size, strength) => {
      ctx.strokeStyle = alpha(shown ? C.hot : color, strength); ctx.lineWidth = .5; ctx.beginPath();
      for (let gx = x + size; gx < x + w - .5; gx += size) { ctx.moveTo(gx, y); ctx.lineTo(gx, y + h); }
      for (let gy = y + size; gy < y + h - .5; gy += size) { ctx.moveTo(x, gy); ctx.lineTo(x + w, gy); }
      ctx.stroke();
    };
    const growing = run && grewAt != null && now - grewAt < GROW_MS + 900 && over == null, fade = growing ? 1 - smooth((now - grewAt - GROW_MS) / 900) : 0;
    if (!shown) { lines(before, .4); if (grown > .5) lines(before / p.scale, .35 * (grown - .5) * 2); }
    else if (growing || run?.growing) { lines(before, .45 * Math.max(fade, run?.growing ? .6 : 0)); lines(before / p.scale, .4 * smooth((grown - .35) / .5) * Math.max(fade, run?.growing ? .7 : 0)); }
    // Sweep of the model over the picture while a step runs.
    if (run && !run.done && !run.stopped && over == null && !still()) {
      const sweep = (now / 1900) % 1.35, sx = x + w * sweep, g = ctx.createLinearGradient(sx - w * .22, 0, sx, 0);
      g.addColorStop(0, alpha(color, 0)); g.addColorStop(1, alpha(color, .3)); ctx.fillStyle = g; ctx.fillRect(sx - w * .22, y, w * .22, h);
    }
    ctx.restore();
    ctx.strokeStyle = alpha(color, .95); ctx.lineWidth = 1.4; box(ctx, x, y, w, h, 4); ctx.stroke();
    if (growing && grown < 1) {
      ctx.strokeStyle = alpha(C.hot, .7 * (1 - grown)); ctx.lineWidth = 2;
      const o = 12 * grown; box(ctx, x - o, y - o, w + 2 * o, h + 2 * o, 6); ctx.stroke();
    }
    const size = small ? (grown > .5 ? `${small[0] * p.scale} × ${small[1] * p.scale}` : `${small[0]} × ${small[1]}`) : grown > .5 ? "Full size" : `1/${p.scale} of the width and height`;
    label(ctx, size, 10, H - 10, color, { weight: 600 });
    const right = over != null ? `Step ${over + 1}${films[over] ? "" : ", no picture yet"}` : !run ? `${p.scale * p.scale}× fewer tokens while it is small` : shown ? "Approximate preview" : "The first picture comes after step 1";
    label(ctx, right, W - 10, H - 10, C.muted, { align: "right" });
  }

  let layout = null;
  function drawPath(now) {
    const area = begin(path);
    if (!area) return false;
    const { ctx, W, H } = area, p = current(), n = steps(), L = 12, slot = (W - 2 * L) / n, top = 24, base = H - 20, tall = base - top;
    layout = { L, slot, n };
    const gap = Math.min(4, slot * .16), size = i => kind(i) === 0 ? 1 / (p.scale * p.scale) : 1;
    for (let i = 0; i < n; i++) {
      const x = L + i * slot + gap / 2, w = slot - gap, h = Math.max(4, tall * size(i)), color = colors[kind(i)];
      const active = run && !run.done && !run.stopped && i === run.step - 1 && i >= run.finished, done = run && i < run.finished;
      const beat = active && !still() ? .5 + .5 * Math.sin(now / 260) : 1;
      ctx.fillStyle = alpha(color, done ? .75 : active ? .3 + .35 * beat : .2); box(ctx, x, base - h, w, h, Math.min(3, w / 3)); ctx.fill();
      if (active || over === i) { ctx.strokeStyle = over === i ? C.hot : color; ctx.lineWidth = 1.2; ctx.stroke(); }
      if (times[i] != null && slot > 27) label(ctx, times[i] < 99.5 ? times[i].toFixed(times[i] < 9.95 ? 1 : 0) + "s" : Math.round(times[i]) + "s", x + w / 2, base + 10, C.soft, { align: "center", size: 9 });
      else if (slot > 13 || i === 0 || i === n - 1 || (i + 1) % 5 === 0) label(ctx, String(i + 1), x + w / 2, base + 10, C.muted, { align: "center", size: 9 });
    }
    // Noise left at the start of each step.
    const Y = s => base - 3 - (tall - 6) * s, X = i => L + i * slot, reach = run ? (run.done ? n : run.finished) : 0;
    const curve = to => { ctx.beginPath(); for (let i = 0; i <= to; i++) ctx[i ? "lineTo" : "moveTo"](X(i), Y(p.schedule[i])); };
    curve(n); ctx.strokeStyle = alpha(C.hot, run ? .35 : .6); ctx.lineWidth = 1.3; ctx.setLineDash([3, 3]); ctx.stroke(); ctx.setLineDash([]);
    if (reach) { curve(reach); ctx.save(); ctx.shadowColor = C.hot; ctx.shadowBlur = 6; ctx.strokeStyle = C.hot; ctx.lineWidth = 1.6; ctx.stroke(); ctx.restore(); }
    if (run) { ctx.fillStyle = C.hot; ctx.beginPath(); ctx.arc(X(reach), Y(p.schedule[reach]), 2.8, 0, 7); ctx.fill(); }
    // The moment it grows.
    const gx = X(p.grow), text = `grows ${p.scale}×`;
    ctx.strokeStyle = alpha(C.hot, .55); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(gx, 17); ctx.lineTo(gx, base); ctx.stroke();
    ctx.font = "600 10px system-ui";
    const tw = ctx.measureText(text).width / 2, tx = clamp(gx, L + tw, W - L - tw);
    label(ctx, text, tx, 10, C.hot, { weight: 600, align: "center" });
    if (tx - tw > 88) label(ctx, "Bars: tokens", L, 10, C.muted);
    if (W - tx - tw > 88) label(ctx, "Line: noise left", W - L, 10, C.muted, { align: "right" });
  }
  path.addEventListener("pointermove", e => {
    if (!layout || !run) return;
    const r = path.getBoundingClientRect(), i = Math.floor(((e.clientX - r.left) * path.clientWidth / r.width - layout.L) / layout.slot);
    const next = i >= 0 && i < layout.n && films[i] ? i : null;
    if (next !== over) { over = next; ticker.wake(); }
  });
  path.addEventListener("pointerleave", () => { over = null; ticker.wake(); });
  path.title = "Move the pointer over a finished step to see its picture.";

  const ticker = clock(ui.host, now => { const a = drawStage(now), b = drawPath(now); return a !== false && b !== false; },
    () => (run && !run.done && !run.stopped) || (grewAt != null && performance.now() - grewAt < GROW_MS + 1000));

  return {
    host: ui.host, clock: ticker,
    plan(values, count, sigmas) { plan = planOf(values, count, sigmas); if (!run) words(); ticker.wake(); },
    reset() { if (run && !run.done) { run.stopped = true; words(); ticker.wake(); } },
    receive(d) {
      if (d.stage === "Plan") {
        films = []; times = []; resize = null; grewAt = null; over = null; small = [d.width, d.height];
        run = { plan: { schedule: d.schedule, grow: d.grow, native: d.native, scale: d.scale, known: true }, step: 1, finished: 0 };
        for (const f of facts) f.textContent = "–";
      } else if (!run) return;
      else if (d.stage === "Done") {
        run.finished = d.step; times[d.step - 1] = d.seconds;
        if (d.picture) films[d.step - 1] = film(d.picture, () => ticker.wake());
      } else if (d.stage === "Sampled") { run.done = true; run.step = run.finished = steps(); }
      else {
        run.step = d.step; run.growing = d.stage === "Upscale";
        if (d.resize != null) resize = d.resize;
        if (run.growing && grewAt == null) grewAt = performance.now();
      }
      words(); ticker.wake();
    },
  };
}
