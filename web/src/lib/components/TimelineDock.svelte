<script lang="ts">
  import { onDestroy } from "svelte";
  import { Select } from "bits-ui";
  import {
    Play,
    Pause,
    SkipBack,
    Repeat,
    Plus,
    Route,
    Scan,
    AlignHorizontalSpaceAround,
    ChevronDown,
    ChevronUp,
    Spline,
  } from "lucide-svelte";
  import { timeline } from "../state/timeline.svelte";
  import { PRESETS, type PresetKind } from "../scene/cameraPath";
  import { cn, ui } from "../utils";

  let lane = $state<HTMLDivElement | null>(null);
  let presetValue = $state("");

  const D = $derived(timeline.durationSec);
  const pct = (t: number) => `${(Math.max(0, Math.min(D, t)) / D) * 100}%`;

  const ticks = $derived.by(() => {
    const step = D > 60 ? 10 : D > 30 ? 5 : D > 15 ? 2 : D > 4 ? 1 : 0.5;
    const out: number[] = [];
    for (let t = 0; t <= D + 1e-6; t += step) out.push(Math.round(t * 100) / 100);
    return { step, values: out };
  });

  function tc(t: number): string {
    return t.toFixed(2).padStart(5, "0");
  }

  function timeAt(clientX: number): number {
    if (!lane) return 0;
    const r = lane.getBoundingClientRect();
    return Math.max(0, Math.min(D, ((clientX - r.left) / Math.max(1, r.width)) * D));
  }

  // ---- scrubbing on ruler / empty track
  let scrubbing = false;
  function onScrubDown(e: PointerEvent) {
    if (e.button !== 0) return;
    timeline.pause();
    scrubbing = true;
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
    timeline.seek(timeAt(e.clientX));
  }
  function onScrubMove(e: PointerEvent) {
    if (scrubbing) timeline.seek(timeAt(e.clientX));
  }
  function onScrubUp() {
    scrubbing = false;
  }
  // Arrows / Space / K reach the lane through the global handler; only Home / End are local.
  function onLaneKey(e: KeyboardEvent) {
    if (e.key === "Home") {
      e.preventDefault();
      timeline.seek(0);
    } else if (e.key === "End") {
      e.preventDefault();
      timeline.seek(D);
    }
  }

  // ---- keyframe diamonds: click selects, horizontal drag moves time_sec
  let drag: { id: string; x0: number; moved: boolean } | null = null;
  function onKfDown(e: PointerEvent, id: string) {
    if (e.button !== 0) return;
    e.stopPropagation();
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
    drag = { id, x0: e.clientX, moved: false };
    timeline.selectKeyframe(id);
  }
  function onKfMove(e: PointerEvent) {
    if (!drag) return;
    if (!drag.moved && Math.abs(e.clientX - drag.x0) < 3) return;
    drag.moved = true;
    const t = Math.round(timeAt(e.clientX) * timeline.fps) / timeline.fps;
    timeline.updateKeyframe(drag.id, { time_sec: t });
    timeline.seek(t);
  }
  function onKfUp() {
    drag = null;
  }

  // ---- global shortcuts (dock is only mounted on the Render tab)
  function typingTarget(): boolean {
    const el = document.activeElement as HTMLElement | null;
    if (!el) return false;
    if (el.isContentEditable) return true;
    // The timeline lane itself is a slider but must keep the dock shortcuts.
    if (lane?.contains(el)) return false;
    if (el.matches("input, textarea, select, [role='slider'], [role='tab'], [role='combobox'], [role='option']")) return true;
    return !!document.querySelector("[role='dialog'][data-state='open'], [role='listbox']");
  }

  function onKey(e: KeyboardEvent) {
    if (e.metaKey || e.ctrlKey || e.altKey || typingTarget()) return;
    const sel = timeline.selectedKeyframeId;
    switch (e.key) {
      case " ":
        e.preventDefault();
        timeline.togglePlay();
        break;
      case "k":
      case "K":
        e.preventDefault();
        timeline.pause();
        timeline.addKeyframeAtPlayhead();
        break;
      case "Delete":
      case "Backspace":
        if (sel) {
          e.preventDefault();
          timeline.deleteKeyframe(sel);
        }
        break;
      case "ArrowLeft":
      case "ArrowRight": {
        e.preventDefault();
        const d = (e.shiftKey ? 1 : 0.1) * (e.key === "ArrowRight" ? 1 : -1);
        const k = timeline.selected;
        if (k && document.activeElement?.closest("[data-kf]")) {
          timeline.updateKeyframe(k.id, { time_sec: k.time_sec + d });
          timeline.seek(k.time_sec + d);
        } else {
          timeline.pause();
          timeline.seek(timeline.currentTime + d);
        }
        break;
      }
    }
  }

  function applyPreset(v: string) {
    if (v) timeline.applyPreset(v as PresetKind);
    presetValue = "";
  }

  onDestroy(() => timeline.pause());

  const toggleCls = (on: boolean) => cn(ui.ghost, "h-7 gap-1.5 px-2 text-[12px]", on && "bg-white/[0.08] text-white");
</script>

<svelte:window onkeydown={onKey} />

<section
  class={cn("flex shrink-0 flex-col border-t border-white/10 bg-[#09090b]", timeline.collapsed ? "h-[38px]" : "h-[168px]")}
  aria-label="Kamerapfad-Timeline"
>
  <!-- Transport -->
  <div class="flex h-9 shrink-0 items-center gap-1 px-2">
    <button class={ui.icon} aria-label="Zum Anfang" title="Zum Anfang" onclick={() => timeline.rewind()}>
      <SkipBack class="size-3.5" />
    </button>
    <button
      class="inline-flex size-7 items-center justify-center rounded-md bg-white text-black transition-colors hover:bg-zinc-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/40 disabled:opacity-40"
      aria-label={timeline.playing ? "Pause (Leertaste)" : "Abspielen (Leertaste)"}
      title={timeline.playing ? "Pause · Leertaste" : "Abspielen · Leertaste"}
      disabled={!timeline.keyframes.length}
      onclick={() => timeline.togglePlay()}
    >
      {#if timeline.playing}<Pause class="size-3.5" />{:else}<Play class="size-3.5" />{/if}
    </button>
    <span class="ml-1.5 font-mono text-[12px] tabular-nums text-zinc-200">
      {tc(timeline.currentTime)}s<span class="text-zinc-600"> / {tc(D)}s</span>
    </span>

    <div class="mx-1.5 h-4 w-px bg-white/10"></div>

    <button class={toggleCls(timeline.loop)} aria-pressed={timeline.loop} title="Pfad als Schleife schließen" onclick={() => (timeline.loop = !timeline.loop)}>
      <Repeat class="size-3.5" />Loop
    </button>
    <button class={cn(ui.ghost, "h-7 gap-1.5 px-2 text-[12px]")} title="Keyframe aus Kamera an Abspielposition · K" onclick={() => timeline.addKeyframeAtPlayhead()}>
      <Plus class="size-3.5" />Keyframe<kbd class="ml-0.5 rounded border border-white/10 px-1 font-mono text-[10px] text-zinc-500">K</kbd>
    </button>

    <Select.Root type="single" value={presetValue} onValueChange={applyPreset} items={PRESETS.map((p) => ({ value: p.value, label: p.label }))}>
      <Select.Trigger class={cn(ui.ghost, "h-7 gap-1.5 px-2 text-[12px] data-[state=open]:bg-white/[0.08] data-[state=open]:text-white")} aria-label="Pfad-Presets">
        <Spline class="size-3.5" />Presets<ChevronDown class="size-3 text-zinc-500" />
      </Select.Trigger>
      <Select.Portal>
        <Select.Content
          side="top"
          sideOffset={6}
          class="z-50 min-w-56 rounded-md border border-white/10 bg-[#111114] p-1 shadow-xl shadow-black/60 outline-none"
        >
          <Select.Viewport>
            {#each PRESETS as p (p.value)}
              <Select.Item
                value={p.value}
                label={p.label}
                class="flex cursor-pointer select-none flex-col rounded px-2 py-1.5 text-[13px] text-zinc-300 outline-none data-[highlighted]:bg-white/[0.08] data-[highlighted]:text-white"
              >
                <span>{p.label}</span>
                <span class="text-[11px] text-zinc-500">{p.hint}</span>
              </Select.Item>
            {/each}
          </Select.Viewport>
        </Select.Content>
      </Select.Portal>
    </Select.Root>

    <div class="flex-1"></div>

    <button class={toggleCls(timeline.showPath)} aria-pressed={timeline.showPath} title="Kamerapfad in der 3D-Ansicht" onclick={() => (timeline.showPath = !timeline.showPath)}>
      <Route class="size-3.5" />3D-Pfad
    </button>
    <button class={toggleCls(timeline.safeFrame)} aria-pressed={timeline.safeFrame} title="Bildausschnitt des Videos zeigen" onclick={() => (timeline.safeFrame = !timeline.safeFrame)}>
      <Scan class="size-3.5" />Safe-Frame
    </button>
    <button
      class={cn(ui.ghost, "h-7 gap-1.5 px-2 text-[12px]")}
      title="Keyframes gleichmäßig verteilen"
      disabled={timeline.keyframes.length < 2}
      onclick={() => timeline.distributeKeyframes()}
    >
      <AlignHorizontalSpaceAround class="size-3.5" />Alle verteilen
    </button>
    <div class="mx-1 h-4 w-px bg-white/10"></div>
    <button
      class={ui.icon}
      aria-label={timeline.collapsed ? "Timeline ausklappen" : "Timeline einklappen"}
      aria-expanded={!timeline.collapsed}
      onclick={() => (timeline.collapsed = !timeline.collapsed)}
    >
      {#if timeline.collapsed}<ChevronUp class="size-4" />{:else}<ChevronDown class="size-4" />{/if}
    </button>
  </div>

  {#if !timeline.collapsed}
    <div class="flex min-h-0 flex-1 flex-col border-t border-white/10 px-4 pb-2 pt-1">
      <div
        bind:this={lane}
        class="relative flex flex-1 cursor-ew-resize select-none flex-col outline-none focus-visible:ring-1 focus-visible:ring-white/20"
        role="slider"
        tabindex="0"
        aria-label="Abspielposition"
        aria-valuemin={0}
        aria-valuemax={D}
        aria-valuenow={Math.round(timeline.currentTime * 100) / 100}
        aria-valuetext={`${timeline.currentTime.toFixed(2)} Sekunden`}
        onpointerdown={onScrubDown}
        onpointermove={onScrubMove}
        onpointerup={onScrubUp}
        onpointercancel={onScrubUp}
        onkeydown={onLaneKey}
        ondblclick={(e) => timeline.insertKeyframeAt(timeAt(e.clientX))}
      >
        <!-- Ruler -->
        <div class="relative h-5 shrink-0">
          {#each ticks.values as t (t)}
            <div class="absolute bottom-0 flex flex-col items-start" style:left={pct(t)}>
              <span class="-translate-x-1/2 text-[10px] tabular-nums text-zinc-600">{Number.isInteger(t) ? t : t.toFixed(1)}s</span>
              <span class="mt-0.5 h-1.5 w-px bg-white/15"></span>
            </div>
          {/each}
        </div>

        <!-- Keyframe track -->
        <div class="relative mt-1 h-10 shrink-0 rounded-[4px] border border-white/10 bg-black/40">
          {#if timeline.loop}
            <div class="pointer-events-none absolute inset-y-0 right-0 w-px bg-white/10" title="Loop-Schluss"></div>
          {/if}
          {#each timeline.keyframes as k (k.id)}
            {#if k.hold_sec > 0}
              <div
                class="pointer-events-none absolute top-1/2 h-3 -translate-y-1/2 rounded-[2px] bg-white/[0.09]"
                style:left={pct(k.time_sec)}
                style:width={`calc(${pct(k.time_sec + k.hold_sec)} - ${pct(k.time_sec)})`}
              ></div>
            {/if}
          {/each}
          {#each timeline.keyframes as k (k.id)}
            {@const sel = k.id === timeline.selectedKeyframeId}
            <button
              data-kf
              class="group absolute top-1/2 flex size-5 -translate-x-1/2 -translate-y-1/2 cursor-grab items-center justify-center outline-none active:cursor-grabbing"
              style:left={pct(k.time_sec)}
              aria-label={`Keyframe ${k.label ?? ""} bei ${k.time_sec.toFixed(2)} s`}
              aria-pressed={sel}
              title={`${k.label ? k.label + " · " : ""}${k.time_sec.toFixed(2)} s · Yaw ${k.yaw_deg.toFixed(0)}°`}
              onpointerdown={(e) => onKfDown(e, k.id)}
              onpointermove={onKfMove}
              onpointerup={onKfUp}
              onpointercancel={onKfUp}
              ondblclick={(e) => e.stopPropagation()}
              onclick={() => timeline.selectKeyframe(k.id)}
            >
              <span
                class={cn(
                  "block rotate-45 border transition-colors group-focus-visible:ring-2 group-focus-visible:ring-white/40",
                  sel ? "size-2.5 border-white bg-white" : "size-2 border-zinc-300 bg-zinc-400 group-hover:bg-zinc-200",
                )}
              ></span>
            </button>
          {/each}
        </div>

        <p class="mt-auto truncate pt-1.5 text-[11px] text-zinc-600">
          Doppelklick fügt Keyframe ein · Raute ziehen verschiebt · <span class="font-mono">Leertaste</span> Play ·
          <span class="font-mono">K</span> Keyframe · <span class="font-mono">←/→</span> 0,1 s · <span class="font-mono">Entf</span> löschen
        </p>

        <!-- Playhead -->
        <div class="pointer-events-none absolute top-0 h-16 w-px -translate-x-1/2 bg-white" style:left={pct(timeline.currentTime)}>
          <span class="absolute -left-[3.5px] top-0 block h-2 w-2 rounded-b-[2px] bg-white"></span>
        </div>
      </div>
    </div>
  {/if}
</section>
