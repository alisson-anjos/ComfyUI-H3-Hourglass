import {app} from "../../scripts/app.js";
import {api} from "../../scripts/api.js";
import {createGrow, GROW_HEIGHT} from "./panels/grow.js";
import {createHourglass, HOURGLASS_HEIGHT} from "./panels/hourglass.js";

// Previous workflows stored preset first. Migrate by name before LiteGraph assigns values.
function moveModeFirst(node) {
    const index = node.widgets.findIndex(w => w.name === "mode");
    if (index <= 0) return;
    const [mode] = node.widgets.splice(index, 1);
    node.widgets.unshift(mode);
    const configure = node.configure;
    node.configure = function (info, ...args) {
        const old = info?.widgets_values;
        if (Array.isArray(old) && ["Hybrid 5", "Hybrid 6", "Balanced 4"].includes(old[0])) {
            const values = old.slice();
            const [selected] = values.splice(index, 1);
            values.unshift(selected ?? "Preset");
            info = {...info, widgets_values: values};
        }
        return configure.call(this, info, ...args);
    };
}

const advancedFields = new Set([
    "start_sigma", "end_sigma", "keep_norm", "detail_percent", "native_every",
    "size_bias", "light_blocks", "opening_budget", "finishing_budget", "detail_gain",
    "temporal_protection", "temporal_consistency",
]);

function updateFields(node, grow, defaults) {
    const values = Object.fromEntries(node.widgets.map(w => [w.name, w.value]));
    const tail = values.final_native;
    const preset = values.mode === "Preset";
    const manual = values.mode === "Manual";
    const percent = !preset && !manual;
    const adapter = node.inputs?.some(i => i.name === "latent_upscaler" && i.link != null);
    const neural = !adapter && values.upscaler !== "TAEH3";
    const dynamic = values.dynamic && !values.early_exit;
    const adaptive = dynamic || values.adaptive_percent > 0 || values.opening_budget > 0 || values.finishing_budget > 0;
    const visible = grow ? {
        preset, grow_sigma: preset, grow_step: manual, native_steps: manual && tail,
        grow_percent: percent, native_end_percent: percent && tail,
        upscaler: !adapter, precision: neural, chunking: neural,
    } : {
        dynamic: !values.early_exit, monitor_percent: dynamic || values.early_exit,
        check_interval: dynamic || values.early_exit, exit_threshold: values.early_exit,
        min_preserve: dynamic, max_preserve: dynamic, sensitivity: dynamic, max_transitions: dynamic,
        hierarchical: adaptive, temporal_consistency: adaptive, temporal_protection: adaptive,
    };
    if (grow) {
        const mode = node.widgets.find(w => w.name === "mode");
        if (mode) mode.label = preset ? "mode · internal steps" : "mode · external steps";
        for (const input of node.inputs ?? []) {
            if (input.name === "latent_image") input.label = "AV latent";
            if (input.name === "sigmas") input.label = preset ? "sigmas (ignored)" : "sigmas (sets steps)";
            if (input.name === "sampler") input.label = preset ? "sampler (ignored)" : "sampler (optional)";
        }
    }
    for (const w of node.widgets) {
        if (!grow && advancedFields.has(w.name)) {
            const linked = node.inputs?.some(i => i.name === w.name && i.link != null);
            const changed = w.value !== defaults[w.name]?.[1]?.default;
            w.hidden = !linked && (visible[w.name] === false || (!values.show_advanced && !changed));
        } else if (Object.hasOwn(visible, w.name)) {
            w.hidden = !visible[w.name];
        }
    }
}

app.registerExtension({
    name: "Hourglass.LiveMetrics",
    beforeRegisterNodeDef(type, data) {
        // LocalH3Grow is the name of the node before it became part of this repository.
        const grow = ["MiniMaxH3GrowSampler", "LocalH3Grow"].includes(data.name);
        if (!grow && data.name !== "MiniMaxH3TokenHourglass") return;
        const created = type.prototype.onNodeCreated;
        type.prototype.onNodeCreated = function () {
            const result = created?.apply(this, arguments);
            const toggle = this.widgets?.find(w => w.name === "live_metrics");
            if (!toggle) return result;
            if (grow) moveModeFirst(this);
            const defaults = {...data.input.required, ...data.input.optional};
            // Append a UI-only switch. Existing positional widget values must stay in order.
            const advanced = grow ? null : this.addWidget("toggle", "show_advanced", false, value => {
                this.properties.hg_show_advanced = Boolean(value);
                queueMicrotask(sync);
            }, {serialize: false});
            if (advanced) advanced.tooltip = "Show sigma limits, detail and temporal controls, budget overrides and experimental settings. Active custom values remain visible when collapsed.";
            const panel = grow ? createGrow() : createHourglass();
            const host = panel.host;
            const height = () => toggle.value ? (grow ? GROW_HEIGHT : HOURGLASS_HEIGHT) : 0;
            const widget = this.addDOMWidget("hg_panel", "div", host, {
                serialize: false, hideOnZoom: false, getMinHeight: height, getMaxHeight: height
            });
            // Shows what the current settings will do. A connected scheduler tells the number of steps.
            const preview = () => {
                const values = Object.fromEntries(this.widgets.map(w => [w.name, w.value]));
                let steps = null, sigmas = null;
                if (grow) {
                    const input = this.inputs?.findIndex(i => i.name === "sigmas") ?? -1;
                    // A node under construction has no graph yet.
                    const source = input >= 0 && this.graph ? this.getInputNode?.(input) : null;
                    const found = Number(source?.widgets?.find(w => w.name === "steps")?.value);
                    if (found >= 2) steps = found;
                    const list = source?.widgets?.find(w => w.name === "sigmas")?.value;
                    const parsed = typeof list === "string" ? (list.match(/\d*\.?\d+/g) ?? []).map(Number) : [];
                    if (parsed.length > 2 && parsed.every((s, i) => !i || s < parsed[i - 1])) sigmas = parsed;
                }
                panel.plan(values, steps, sigmas);
            };
            const sync = () => {
                updateFields(this, grow, defaults);
                panel.clock.show(Boolean(toggle.value));
                preview();
                host.style.display = toggle.value ? "" : "none";
                widget.hidden = !toggle.value;
                const size = this.computeSize();
                this.setSize([Math.max(this.size[0], size[0], toggle.value ? 390 : 0), size[1]]);
                this.setDirtyCanvas(true, true);
            };
            const controls = new Set(["mode", "upscaler", "final_native", "live_metrics", "dynamic",
                "early_exit", "adaptive_percent", "opening_budget", "finishing_budget"]);
            for (const w of this.widgets) {
                if (w.name === "control_after_generate") w.tooltip = "Keep the seed fixed or change it after each generation.";
                const layout = controls.has(w.name) || (!grow && advancedFields.has(w.name));
                const prev = w.callback;
                w.callback = function (...args) {
                    const value = prev?.apply(this, args);
                    queueMicrotask(layout ? sync : preview);
                    return value;
                };
            }
            const connected = this.onConnectionsChange;
            this.onConnectionsChange = function (...args) {
                const value = connected?.apply(this, args);
                queueMicrotask(sync);
                return value;
            };
            const configured = this.onConfigure;
            this.onConfigure = function (...args) {
                const result = configured?.apply(this, args);
                if (advanced) advanced.value = this.properties?.hg_show_advanced === true;
                sync();
                queueMicrotask(sync);
                return result;
            };
            sync();
            const receive = ({detail}) => {
                if (toggle.value && String(detail.node) === String(this.id)) panel.receive(detail);
            };
            const stopped = () => panel.reset();
            host.addEventListener("pointerenter", preview);
            const events = [["h3-grow-monitor", receive], ["execution_interrupted", stopped], ["execution_error", stopped]];
            const added = this.onAdded, removed = this.onRemoved;
            this.onAdded = function (...args) {
                for (const [name, handler] of events) api.addEventListener(name, handler);
                panel.clock.start();
                queueMicrotask(preview);
                return added?.apply(this, args);
            };
            this.onRemoved = function (...args) {
                for (const [name, handler] of events) api.removeEventListener(name, handler);
                panel.clock.stop();
                return removed?.apply(this, args);
            };
            return result;
        };
    }
});
