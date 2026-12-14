<script lang="ts">
  import { Play, Square, LoaderCircle, TriangleAlert } from "lucide-svelte";
  import { studio } from "../state/studio.svelte";
  import type { BgMode, Device, Quality, Style } from "../api/client";
  import SelectField from "./ui/SelectField.svelte";
  import SliderField from "./ui/SliderField.svelte";
  import LossChart from "./LossChart.svelte";
  import { cn, fmt, ui } from "../utils";

  const qualityItems: { value: Quality; label: string; hint: string }[] = [
    { value: "fast", label: "Schnell", hint: "fast · kurze Iteration" },
    { value: "standard", label: "Standard", hint: "standard · ausgewogen" },
    { value: "high", label: "Hoch", hint: "high · mehr Schritte, höhere Auflösung" },
  ];
  const styleItems: { value: Style; label: string; hint: string }[] = [
    { value: "staggered", label: "Staggered", hint: "gestaffelte Tiefenebenen" },
    { value: "hybrid", label: "Hybrid", hint: "Hülle + gestaffelte Ebenen" },
    { value: "shell", label: "Shell", hint: "nur Visual-Hull-Oberfläche" },
  ];
  const bgItems: { value: BgMode; label: string; hint: string }[] = [
    { value: "any", label: "Transparent", hint: "any · Hintergrund egal" },
    { value: "fixed", label: "Fest", hint: "fixed · feste Hintergrundfarbe" },
  ];
  const deviceItems: { value: Device; label: string; hint: string }[] = [
    { value: "auto", label: "Automatisch", hint: "auto · Rust/Brush (Metal) → MPS → CPU" },
    { value: "brush", label: "Rust · Brush (Metal)", hint: "nativer wgpu/Metal-Trainer (~20× schneller)" },
    { value: "mps", label: "MPS", hint: "Apple-GPU (Metal)" },
    { value: "cpu", label: "CPU", hint: "langsam, immer verfügbar" },
  ];

  const job = $derived(studio.job);
  const running = $derived(studio.running);
  const visibleViews = $derived(studio.views.filter((v) => v.visible).length);

  function elapsed(s: number | null | undefined): string {
    if (s == null || !Number.isFinite(s)) return "–";
    const m = Math.floor(s / 60);
    const r = Math.floor(s % 60);
    return m ? `${m}:${String(r).padStart(2, "0")} min` : `${r} s`;
  }
  const statusLabel: Record<string, string> = {
    queued: "In Warteschlange",
    running: "Läuft",
    done: "Fertig",
    cancelled: "Abgebrochen",
    error: "Fehler",
  };
</script>

<div class="flex flex-col gap-5 p-4">
  <section class="grid grid-cols-2 gap-3">
    <SelectField label="Qualität" bind:value={studio.settings.quality} items={qualityItems} disabled={running} />
    <SelectField label="Stil" bind:value={studio.settings.style} items={styleItems} disabled={running} />
    <SelectField label="Hintergrund" bind:value={studio.settings.bg_mode} items={bgItems} disabled={running} />
    {#if studio.engineKind === "server"}
      <SelectField label="Device" bind:value={studio.settings.device} items={deviceItems} disabled={running} />
    {:else}
      <div class="flex min-w-0 flex-col gap-1.5">
        <span class={ui.label}>Engine</span>
        <span class="flex h-8 items-center truncate rounded-md border border-white/10 px-2.5 text-[12px] text-zinc-400" title={studio.status?.detail}>
          {studio.status?.mock ? "Mock-Engine" : "Browser (WebGPU)"}
        </span>
      </div>
    {/if}
  </section>

  {#if studio.settings.bg_mode === "fixed"}
    <label class="-mt-2 flex items-center justify-between gap-3">
      <span class={ui.label}>Hintergrundfarbe</span>
      <span class="flex items-center gap-2">
        <span class="text-[12px] tabular-nums text-zinc-400">{studio.settings.bg_color}</span>
        <input
          type="color"
          class="h-7 w-10 cursor-pointer rounded border border-white/10 bg-black p-0.5"
          value={studio.settings.bg_color}
          disabled={running}
          aria-label="Hintergrundfarbe"
          oninput={(e) => (studio.settings.bg_color = e.currentTarget.value)}
        />
      </span>
    </label>
  {/if}

  <section class="flex flex-col gap-4">
    <SliderField label="Splats" bind:value={studio.settings.num_splats} min={2000} max={16000} step={500} format={(v) => v.toLocaleString("de-DE")} disabled={running} />
    <SliderField label="SH Grad" bind:value={studio.settings.sh_degree} min={0} max={3} step={1} disabled={running} />
    <SliderField label="Tiefenstreuung" bind:value={studio.settings.depth_spread} min={0} max={1} step={0.01} format={(v) => v.toFixed(2)} disabled={running} />
  </section>

  {#if running}
    <button class={cn(ui.secondary, "h-9 w-full")} onclick={() => studio.cancelTraining()}>
      <Square class="size-3.5" /> Abbrechen
    </button>
  {:else}
    <button
      class={cn(ui.primary, "h-9 w-full")}
      onclick={() => studio.startTraining()}
      disabled={!studio.online || !visibleViews || studio.starting}
    >
      {#if studio.starting}<LoaderCircle class="size-3.5 animate-spin" />{:else}<Play class="size-3.5" />{/if}
      3DGS Training starten
    </button>
    {#if !visibleViews}
      <p class="-mt-3 text-center text-[11px] text-zinc-600">Erst Ansichten platzieren</p>
    {:else if !studio.online}
      <p class="-mt-3 text-center text-[11px] text-zinc-600">{studio.status?.problem ?? "Engine nicht verfügbar"}</p>
    {/if}
  {/if}

  {#if job}
    <section class="flex flex-col gap-3">
      <div class="flex items-center justify-between text-[12px]">
        <span class="flex items-center gap-1.5 text-zinc-200">
          {#if running}<LoaderCircle class="size-3.5 animate-spin text-zinc-400" />{/if}
          {statusLabel[String(job.status)] ?? job.status}
          {#if job.stage}<span class="text-zinc-500">· {job.stage}</span>{/if}
        </span>
        <span class="tabular-nums text-zinc-400">
          {job.step ?? 0}{#if job.total_steps}<span class="text-zinc-600"> / {job.total_steps}</span>{/if}
        </span>
      </div>
      <div class="h-1 w-full overflow-hidden rounded-full bg-white/10" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(studio.progress * 100)}>
        <div class="h-full bg-white transition-[width] duration-300" style:width={`${studio.progress * 100}%`}></div>
      </div>

      <dl class="grid grid-cols-3 gap-px overflow-hidden rounded-md border border-white/10 bg-white/10 text-[12px]">
        {#each [["Loss", fmt(job.loss, 4)], ["Recon", fmt(job.recon, 4)], ["Splats", job.num_splats != null ? job.num_splats.toLocaleString("de-DE") : "–"], ["Auflösung", job.resolution ? `${job.resolution}px` : "–"], ["Zeit", elapsed(job.elapsed_sec)], ["Fortschritt", `${Math.round(studio.progress * 100)}%`]] as [k, v] (k)}
          <div class="bg-[#09090b] px-2.5 py-2">
            <dt class="text-[10px] uppercase tracking-[0.06em] text-zinc-500">{k}</dt>
            <dd class="mt-0.5 font-medium tabular-nums text-zinc-100">{v}</dd>
          </div>
        {/each}
      </dl>

      {#if job.vh_coverage_pct != null && studio.views.length}
        <div class="flex flex-col gap-1.5">
          <span class={ui.label}>Visual-Hull-Abdeckung</span>
          <div class="flex flex-wrap gap-1">
            {#each studio.views.filter((v) => v.visible) as v, i (v.id)}
              {@const c = studio.coverageFor(v, i)}
              <span
                class={cn(
                  "inline-flex items-center gap-1 rounded border px-1.5 py-0.5 text-[11px] tabular-nums",
                  c == null ? "border-white/10 text-zinc-500" : c >= 90 ? "border-white/15 text-zinc-200" : c >= 70 ? "border-amber-400/25 text-amber-200/90" : "border-red-400/30 text-red-200/90",
                )}
              >
                <span class="max-w-20 truncate text-zinc-500">{v.name}</span>{c == null ? "–" : `${fmt(c, 1)}%`}
              </span>
            {/each}
          </div>
        </div>
      {/if}

      <LossChart history={studio.history} totalSteps={job.total_steps} />

      {#if job.status === "error" && job.error}
        <div class="flex gap-2 rounded-md border border-red-500/25 bg-[#140a0a] p-2.5 text-[12px] text-red-200">
          <TriangleAlert class="mt-px size-3.5 shrink-0" />
          <span class="break-words">{job.error}</span>
        </div>
      {/if}

      <p class="text-[11px] text-zinc-600">
        Snapshots und das finale Modell werden automatisch in die 3D-Ansicht geladen.
        {#if studio.jobId}<span class="font-mono text-zinc-700">· {studio.jobId}</span>{/if}
      </p>
    </section>
  {/if}
</div>
