<script lang="ts">
  import { Dialog } from "bits-ui";
  import { Camera, Copy, Trash2, Clapperboard, Square, LoaderCircle, FileDown, Maximize, X, TriangleAlert, Diamond } from "lucide-svelte";
  import { studio } from "../state/studio.svelte";
  import { timeline, type RenderBgMode, type ResolutionPreset } from "../state/timeline.svelte";
  import { api, type RenderDevice, type RenderFormat, type RenderQuality } from "../api/client";
  import type { KeyframeEasing, PathInterpolation } from "../scene/cameraPath";
  import SelectField from "./ui/SelectField.svelte";
  import NumberInput from "./ui/NumberInput.svelte";
  import { cn, fmt, ui } from "../utils";

  const formatItems: { value: RenderFormat; label: string; hint: string }[] = [
    { value: "mp4", label: "MP4 · H.264", hint: "überall abspielbar" },
    { value: "webm", label: "WebM · VP9", hint: "kleiner, für das Web" },
    { value: "gif", label: "GIF", hint: "ohne ffmpeg, große Dateien" },
  ];
  const resolutionItems: { value: ResolutionPreset; label: string; hint: string }[] = [
    { value: "720p", label: "1280×720", hint: "HD · 16:9" },
    { value: "1080p", label: "1920×1080", hint: "Full HD · 16:9" },
    { value: "square", label: "1080×1080", hint: "Quadrat · 1:1" },
    { value: "portrait", label: "1080×1920", hint: "Hochformat · 9:16 (Reels)" },
    { value: "4k", label: "3840×2160", hint: "4K UHD · 16:9" },
    { value: "custom", label: "Custom", hint: "eigene Breite × Höhe" },
  ];
  const fpsItems = [
    { value: "24", label: "24 fps" },
    { value: "30", label: "30 fps" },
    { value: "60", label: "60 fps" },
  ];
  const interpItems: { value: PathInterpolation; label: string; hint: string }[] = [
    { value: "catmull_rom", label: "Catmull-Rom", hint: "weiche Kurve durch alle Keyframes" },
    { value: "linear", label: "Linear", hint: "gerade Abschnitte" },
  ];
  const qualityItems: { value: RenderQuality; label: string; hint: string }[] = [
    { value: "fast", label: "Schnell", hint: "kleinere Datei, schneller" },
    { value: "standard", label: "Standard", hint: "ausgewogen" },
    { value: "high", label: "Hoch", hint: "beste Qualität" },
  ];
  const bgItems: { value: RenderBgMode; label: string; hint: string }[] = [
    { value: "viewport", label: "Viewport", hint: "#050507 wie die 3D-Ansicht" },
    { value: "black", label: "Schwarz", hint: "#000000" },
    { value: "white", label: "Weiß", hint: "#ffffff" },
    { value: "checker", label: "Schachbrett", hint: "Transparenz-Muster" },
    { value: "custom", label: "Benutzer", hint: "eigene Farbe" },
  ];
  const deviceItems: { value: RenderDevice; label: string; hint: string }[] = [
    { value: "auto", label: "Automatisch", hint: "Brush (Metal) → PyTorch" },
    { value: "brush", label: "Brush Metal", hint: "nativer wgpu/Metal-Renderer" },
    { value: "mps", label: "PyTorch MPS/CPU", hint: "Apple-GPU, sonst CPU" },
  ];
  const easingItems: { value: KeyframeEasing; label: string; hint: string }[] = [
    { value: "spline", label: "Spline", hint: "weich, bremst an Halte-Punkten" },
    { value: "ease_in_out", label: "Ease In/Out", hint: "sanft an- und abbremsen" },
    { value: "ease_in", label: "Ease In", hint: "sanft anfahren" },
    { value: "ease_out", label: "Ease Out", hint: "sanft abbremsen" },
    { value: "linear", label: "Linear", hint: "konstante Geschwindigkeit" },
  ];

  const kf = $derived(timeline.selected);
  const kfIndex = $derived(kf ? timeline.sorted.findIndex((k) => k.id === kf.id) : -1);
  const job = $derived(timeline.renderJob);
  const done = $derived(job?.status === "done" && !!timeline.renderId);
  const blocker = $derived(timeline.renderBlocker);

  const videoUrl = $derived(done && timeline.renderId ? (job?.video_url ?? api.renderVideoUrl(timeline.renderId)) : null);
  const downloadUrl = $derived(done && timeline.renderId ? (job?.download_url ?? api.renderVideoUrl(timeline.renderId, true)) : null);
  const isGif = $derived(job?.format === "gif");

  const progress = $derived(job ? (job.status === "done" ? 1 : Math.min(1, job.progress ?? (job.total_frames ? (job.frame ?? 0) / job.total_frames : 0))) : 0);
  const renderFps = $derived(job?.frame && job.elapsed_sec ? job.frame / job.elapsed_sec : null);
  const restSec = $derived(renderFps && job?.total_frames ? Math.max(0, (job.total_frames - (job.frame ?? 0)) / renderFps) : null);
  const engineLabel = $derived(job?.engine === "brush" ? "Metal" : job?.engine === "torch" ? "PyTorch" : (job?.engine ?? "–"));

  let lightbox = $state(false);

  function bytes(n: number | null | undefined): string {
    if (!n) return "–";
    if (n < 1024 * 1024) return `${(n / 1024).toFixed(0)} KB`;
    return `${(n / 1024 / 1024).toFixed(1)} MB`;
  }
  function secs(s: number | null): string {
    if (s == null || !Number.isFinite(s)) return "–";
    return s >= 60 ? `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, "0")} min` : `${Math.ceil(s)} s`;
  }

  function snapToView(id: string) {
    const v = studio.views.find((x) => x.id === id);
    if (!kf || !v) return;
    timeline.updateKeyframe(kf.id, { yaw_deg: v.yaw_deg, pitch_deg: v.pitch_deg, distance: v.distance, fov_deg: v.fov_deg, label: v.name });
    timeline.seek(kf.time_sec);
  }

  function setPose(field: "yaw_deg" | "pitch_deg" | "distance" | "fov_deg", v: number) {
    if (!kf) return;
    timeline.updateKeyframe(kf.id, { [field]: v });
    timeline.seek(kf.time_sec);
  }
</script>

<div class="flex flex-col">
  <!-- 1 · Active keyframe -->
  <section class="flex flex-col gap-3 border-b border-white/10 p-4">
    <div class="flex items-center justify-between">
      <span class={ui.label}>Aktiver Keyframe</span>
      {#if kf}
        <span class="flex items-center gap-0.5">
          <span class="mr-1 text-[11px] tabular-nums text-zinc-500">{kfIndex + 1} / {timeline.keyframes.length}</span>
          <button class={ui.icon} aria-label="Keyframe duplizieren" title="Duplizieren" onclick={() => timeline.duplicateKeyframe(kf.id)}>
            <Copy class="size-3.5" />
          </button>
          <button class={ui.icon} aria-label="Keyframe löschen" title="Löschen · Entf" onclick={() => timeline.deleteKeyframe(kf.id)}>
            <Trash2 class="size-3.5" />
          </button>
        </span>
      {/if}
    </div>

    {#if kf}
      <div class="grid grid-cols-2 gap-3">
        <NumberInput label="Zeit" value={kf.time_sec} step={0.1} min={0} max={timeline.durationSec} digits={2} suffix="s" onchange={(v) => { timeline.updateKeyframe(kf.id, { time_sec: v }); timeline.seek(v); }} />
        <NumberInput label="Halt" value={kf.hold_sec} step={0.1} min={0} max={timeline.durationSec} digits={2} suffix="s" onchange={(v) => timeline.updateKeyframe(kf.id, { hold_sec: v })} />
      </div>

      <div class="grid grid-cols-4 gap-2">
        <NumberInput label="Yaw" value={kf.yaw_deg} step={1} digits={1} suffix="°" onchange={(v) => setPose("yaw_deg", ((v % 360) + 360) % 360)} />
        <NumberInput label="Pitch" value={kf.pitch_deg} step={1} min={-89.5} max={89.5} digits={1} suffix="°" onchange={(v) => setPose("pitch_deg", v)} />
        <NumberInput label="Dist" value={kf.distance} step={0.05} min={0.3} max={20} digits={2} onchange={(v) => setPose("distance", v)} />
        <NumberInput label="FOV" value={kf.fov_deg} step={1} min={10} max={110} digits={1} suffix="°" onchange={(v) => setPose("fov_deg", v)} />
      </div>

      <button class={cn(ui.secondary, "w-full")} onclick={() => timeline.captureCameraInto(kf.id)}>
        <Camera class="size-3.5" /> Aus Kamera übernehmen
      </button>

      {#if studio.views.length}
        <div class="flex flex-col gap-1.5">
          <span class={ui.label}>View-Snap</span>
          <div class="flex flex-wrap gap-1">
            {#each studio.views as v (v.id)}
              {@const on = Math.abs(v.yaw_deg - kf.yaw_deg) < 0.05 && Math.abs(v.pitch_deg - kf.pitch_deg) < 0.05 && Math.abs(v.distance - kf.distance) < 0.001}
              <button class={cn(ui.chip, "h-6 px-2 text-[11px]", on && ui.chipActive)} title={`Keyframe auf „${v.name}“ setzen`} onclick={() => snapToView(v.id)}>
                <span class="text-zinc-500">{fmt(v.yaw_deg, 0)}°</span><span class="max-w-20 truncate">{v.name}</span>
              </button>
            {/each}
          </div>
        </div>
      {/if}

      <SelectField label="Easing" bind:value={() => kf.easing, (v) => timeline.updateKeyframe(kf.id, { easing: v })} items={easingItems} />
    {:else}
      <div class="flex items-center gap-3 rounded-md border border-dashed border-white/10 px-3 py-3">
        <Diamond class="size-3.5 shrink-0 text-zinc-500" />
        <p class="text-[12px] leading-relaxed text-zinc-500">
          Raute in der Timeline anklicken oder mit <span class="font-mono text-zinc-300">K</span> einen Keyframe aus der aktuellen Kamera setzen.
          <span class="tabular-nums text-zinc-600">· {timeline.keyframes.length} Keyframes</span>
        </p>
      </div>
    {/if}
  </section>

  <!-- 2 · Camera & video settings -->
  <section class="flex flex-col gap-3 border-b border-white/10 p-4">
    <span class={ui.label}>Kamera- & Video-Einstellungen</span>
    <div class="grid grid-cols-2 gap-3">
      <SelectField label="Format" bind:value={timeline.format} items={formatItems} disabled={timeline.rendering} />
      <SelectField
        label="Auflösung"
        bind:value={() => timeline.resolutionPreset, (v) => timeline.setResolutionPreset(v)}
        items={resolutionItems}
        disabled={timeline.rendering}
      />
      {#if timeline.resolutionPreset === "custom"}
        <NumberInput label="Breite" value={timeline.width} step={2} min={64} max={4096} digits={0} suffix="px" onchange={(v) => (timeline.width = Math.round(v / 2) * 2)} />
        <NumberInput label="Höhe" value={timeline.height} step={2} min={64} max={4096} digits={0} suffix="px" onchange={(v) => (timeline.height = Math.round(v / 2) * 2)} />
      {/if}
      <SelectField label="FPS" bind:value={() => String(timeline.fps), (v) => (timeline.fps = Number(v))} items={fpsItems} disabled={timeline.rendering} />
      <NumberInput label="Dauer" value={timeline.durationSec} step={0.5} min={0.5} max={120} digits={2} suffix="s" onchange={(v) => timeline.setDuration(v)} />
      <SelectField label="Interpolation" bind:value={timeline.interpolation} items={interpItems} />
      <SelectField label="Qualität" bind:value={timeline.quality} items={qualityItems} disabled={timeline.rendering} />
      <SelectField label="Hintergrund" bind:value={timeline.bgMode} items={bgItems} disabled={timeline.rendering} />
      <SelectField label="Device" bind:value={timeline.device} items={deviceItems} disabled={timeline.rendering} />
    </div>
    {#if timeline.bgMode === "custom"}
      <label class="flex items-center justify-between gap-3">
        <span class={ui.label}>Hintergrundfarbe</span>
        <span class="flex items-center gap-2">
          <span class="text-[12px] tabular-nums text-zinc-400">{timeline.bgColor}</span>
          <input
            type="color"
            class="h-7 w-10 cursor-pointer rounded border border-white/10 bg-black p-0.5"
            value={timeline.bgColor}
            aria-label="Hintergrundfarbe"
            oninput={(e) => (timeline.bgColor = e.currentTarget.value)}
          />
        </span>
      </label>
    {/if}
    <p class="text-[11px] tabular-nums text-zinc-600">
      {timeline.totalFrames} Frames · {timeline.width}×{timeline.height} · {timeline.loop ? "Loop" : "einmalig"}
    </p>
  </section>

  <!-- 3 · Render & output -->
  <section class="flex flex-col gap-3 p-4">
    <span class={ui.label}>Render & Ausgabe</span>

    {#if timeline.rendering}
      <button class={cn(ui.secondary, "h-9 w-full")} onclick={() => timeline.cancelRender()}>
        <Square class="size-3.5" /> Abbrechen
      </button>
    {:else}
      <button class={cn(ui.primary, "h-9 w-full")} disabled={!!blocker || timeline.renderStarting} onclick={() => timeline.startRender()}>
        {#if timeline.renderStarting}<LoaderCircle class="size-3.5 animate-spin" />{:else}<Clapperboard class="size-3.5" />{/if}
        Video rendern
      </button>
      {#if blocker}
        <p class="-mt-1.5 text-center text-[11px] text-zinc-600">{blocker}</p>
      {:else if studio.splatSource?.kind === "local"}
        <p class="-mt-1.5 text-center text-[11px] text-zinc-600">Lokale .ply wird beim ersten Render hochgeladen</p>
      {/if}
    {/if}

    {#if job}
      <div class="flex flex-col gap-2">
        <div class="h-1 w-full overflow-hidden rounded-full bg-white/10" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(progress * 100)}>
          <div class="h-full bg-white transition-[width] duration-300" style:width={`${progress * 100}%`}></div>
        </div>
        <div class="flex items-center justify-between gap-2 text-[11px] tabular-nums text-zinc-400">
          <span>Frame {job.frame ?? 0}/{job.total_frames ?? timeline.totalFrames}</span>
          <span>{renderFps ? `${renderFps.toFixed(1)} fps` : "– fps"}</span>
          <span>{timeline.rendering ? `Rest ${secs(restSec)}` : (job.stage ?? job.status)}</span>
          <span class="text-zinc-500" title={job.adapter ?? undefined}>{engineLabel}</span>
        </div>
      </div>

      {#if job.status === "error" && job.error}
        <div class="flex gap-2 rounded-md border border-red-500/25 bg-[#140a0a] p-2.5 text-[12px] text-red-200">
          <TriangleAlert class="mt-px size-3.5 shrink-0" />
          <span class="break-words">{job.error}</span>
        </div>
      {/if}
    {/if}

    {#if done && videoUrl}
      <div class="overflow-hidden rounded-md border border-white/10 bg-black">
        {#if isGif}
          <img src={videoUrl} alt="Gerendertes GIF" class="max-h-64 w-full object-contain" />
        {:else}
          <!-- svelte-ignore a11y_media_has_caption -->
          <video src={videoUrl} controls autoplay loop muted playsinline class="max-h-64 w-full bg-black object-contain"></video>
        {/if}
      </div>
      <div class="flex items-center gap-2">
        <span class="mr-auto text-[11px] tabular-nums text-zinc-500">
          {(job?.format ?? timeline.format).toUpperCase()} · {job?.width ?? timeline.width}×{job?.height ?? timeline.height} · {bytes(job?.size_bytes)}
        </span>
        <button class={cn(ui.ghost, "h-7 px-2 text-[12px]")} onclick={() => (lightbox = true)}><Maximize class="size-3.5" /> Vollbild</button>
        <a class={cn(ui.primary, "h-7 px-2.5 text-[12px]")} href={downloadUrl} download><FileDown class="size-3.5" /> Download</a>
      </div>
    {/if}
  </section>
</div>

<Dialog.Root bind:open={lightbox}>
  <Dialog.Portal>
    <Dialog.Overlay class="fixed inset-0 z-50 bg-black/85" />
    <Dialog.Content
      class="fixed left-1/2 top-1/2 z-50 flex max-h-[calc(100dvh-48px)] w-[min(1400px,calc(100vw-32px))] -translate-x-1/2 -translate-y-1/2 flex-col overflow-hidden rounded-lg border border-white/10 bg-[#09090b] outline-none"
    >
      <div class="flex h-11 shrink-0 items-center justify-between border-b border-white/10 px-3">
        <Dialog.Title class="text-[13px] font-medium tabular-nums text-zinc-100">
          Render · {job?.width ?? timeline.width}×{job?.height ?? timeline.height}
        </Dialog.Title>
        <div class="flex items-center gap-1">
          {#if downloadUrl}
            <a class={cn(ui.ghost, "h-7 text-[12px]")} href={downloadUrl} download><FileDown class="size-3.5" /> Download</a>
          {/if}
          <Dialog.Close class={ui.icon} aria-label="Schließen"><X class="size-4" /></Dialog.Close>
        </div>
      </div>
      <div class="flex min-h-0 flex-1 items-center justify-center bg-black p-3">
        {#if videoUrl}
          {#if isGif}
            <img src={videoUrl} alt="Gerendertes GIF" class="max-h-[calc(100dvh-120px)] max-w-full object-contain" />
          {:else}
            <!-- svelte-ignore a11y_media_has_caption -->
            <video src={videoUrl} controls autoplay loop muted playsinline class="max-h-[calc(100dvh-120px)] max-w-full"></video>
          {/if}
        {/if}
      </div>
    </Dialog.Content>
  </Dialog.Portal>
</Dialog.Root>
