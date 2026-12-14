<script lang="ts">
  import { onMount } from "svelte";
  import { Slider } from "bits-ui";
  import { ImagePlus, FileBox, Grid3x3, Image, Camera, Rotate3d, CircleDashed, X, LoaderCircle, Upload } from "lucide-svelte";
  import { ViewportScene } from "../scene/ViewportScene";
  import { studio } from "../state/studio.svelte";
  import { timeline } from "../state/timeline.svelte";
  import { sampleCameraPath } from "../scene/cameraPath";
  import { cn, fmt, ui } from "../utils";

  let host: HTMLDivElement;
  let imageInput: HTMLInputElement;
  let plyInput: HTMLInputElement;
  let scene = $state<ViewportScene | null>(null);
  let dragDepth = $state(0);
  let dragKind = $state<"image" | "ply" | "mixed">("image");
  let vpW = $state(0);
  let vpH = $state(0);

  onMount(() => {
    const vp = new ViewportScene(host, {
      onCameraChange: (p) => (studio.pose = p),
      onHoverView: (id) => (studio.hoverViewId = id),
      onSelectView: (id) => {
        timeline.pause();
        studio.flyToView(id);
      },
      onSelectKeyframe: (id) => timeline.selectKeyframe(id),
      onUserInteract: () => timeline.pause(),
    });
    studio.viewport = vp;
    scene = vp;
    return () => {
      studio.viewport = null;
      scene = null;
      vp.dispose();
    };
  });

  $effect(() => {
    if (!scene) return;
    scene.setViews(
      studio.views.map((v) => ({
        id: v.id,
        url: v.url,
        yaw_deg: v.yaw_deg,
        pitch_deg: v.pitch_deg,
        distance: v.distance,
        fov_deg: v.fov_deg,
        visible: v.visible,
      })),
    );
  });
  $effect(() => scene?.setActiveView(studio.activeViewId ?? studio.hoverViewId));
  $effect(() => scene?.setGridVisible(studio.showGrid));
  $effect(() => scene?.setCardsVisible(studio.showCards));
  $effect(() => scene?.setFrustumsVisible(studio.showFrustums));
  $effect(() => scene?.setBoundsVisible(studio.showBounds));
  $effect(() => scene?.setAutoRotate(studio.turntable));

  // Camera path overlay (Render tab). Reads path inputs only, never `currentTime`,
  // so scrubbing does not rebuild geometry every frame.
  const renderTab = $derived(studio.tab === "render");
  $effect(() => {
    if (!scene) return;
    const visible = renderTab && timeline.showPath && timeline.keyframes.length > 0;
    if (!visible) {
      scene.setCameraPath([], [], false);
      return;
    }
    const steps = Math.min(720, Math.max(96, Math.round(timeline.durationSec * 40)));
    const points = sampleCameraPath(timeline.keyframes, timeline.durationSec, steps, timeline.interpolation, timeline.loop);
    const markers = timeline.keyframes.map((k) => ({
      id: k.id,
      pose: { yaw_deg: k.yaw_deg, pitch_deg: k.pitch_deg, distance: k.distance, fov_deg: k.fov_deg },
      active: k.id === timeline.selectedKeyframeId,
    }));
    scene.setCameraPath(points, markers, true);
  });

  // Safe frame: the render aspect fitted into the viewport (full height when pillarboxed).
  const frame = $derived.by(() => {
    const aspect = timeline.width / Math.max(1, timeline.height);
    if (!vpW || !vpH || !Number.isFinite(aspect) || aspect <= 0) return null;
    const w = vpW / vpH > aspect ? vpH * aspect : vpW;
    const h = w / aspect;
    return { x: (vpW - w) / 2, y: (vpH - h) / 2, w, h };
  });

  const snaps = [
    { label: "0°", pose: () => ({ yaw_deg: 0 }) },
    { label: "120°", pose: () => ({ yaw_deg: 120 }) },
    { label: "240°", pose: () => ({ yaw_deg: 240 }) },
    { label: "Front", pose: () => ({ yaw_deg: 0, pitch_deg: 0 }) },
    { label: "Side", pose: () => ({ yaw_deg: 90, pitch_deg: 0 }) },
    // 89.5° like cameras.py's orthogonal preset: avoids the exact pole.
    { label: "Top", pose: () => ({ yaw_deg: 0, pitch_deg: 89.5 }) },
  ];

  const sliderFov = $derived(Math.max(15, Math.min(90, Math.round(studio.pose.fov_deg * 2) / 2)));

  function snap(p: { yaw_deg?: number; pitch_deg?: number }) {
    studio.activeViewId = null;
    scene?.flyTo(p, 750);
  }

  function isPly(f: File) {
    return /\.ply$/i.test(f.name);
  }
  function isImage(f: File) {
    return (
      /^image\/(png|jpe?g|webp|heic|heif|heic-sequence|heif-sequence)$/.test(f.type) ||
      /\.(png|jpe?g|webp|heic|heif)$/i.test(f.name)
    );
  }

  function handleFiles(list: FileList | File[] | null | undefined) {
    const files = Array.from(list ?? []);
    const ply = files.find(isPly);
    if (ply) void studio.loadLocalPly(ply);
    const images = files.filter(isImage);
    if (images.length) {
      if (!studio.online) studio.flash(studio.status?.problem ?? "Engine nicht verfügbar: Bilder können nicht geladen werden", "error");
      else void studio.addImages(images);
    }
    if (!ply && !images.length && files.length) studio.flash("Nur PNG, JPG/JPEG, WebP, HEIC/HEIF oder .ply", "error");
  }

  function onDragEnter(e: DragEvent) {
    if (!e.dataTransfer?.types.includes("Files")) return;
    e.preventDefault();
    dragDepth++;
    const items = Array.from(e.dataTransfer.items ?? []);
    const hasImg = items.some((i) => i.type.startsWith("image/"));
    // WKWebView reports an empty type for .heic/.ply drags: never claim "ply" for unknown items.
    const hasUnknown = items.some((i) => !i.type);
    const hasNonImg = items.some((i) => i.type && !i.type.startsWith("image/"));
    dragKind = hasImg && (hasUnknown || hasNonImg) ? "mixed" : hasImg ? "image" : hasUnknown ? "mixed" : "ply";
  }
  function onDragOver(e: DragEvent) {
    if (!e.dataTransfer?.types.includes("Files")) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = "copy";
  }
  function onDragLeave() {
    dragDepth = Math.max(0, dragDepth - 1);
  }
  function onDrop(e: DragEvent) {
    e.preventDefault();
    dragDepth = 0;
    handleFiles(e.dataTransfer?.files);
  }

  const toggles = $derived([
    { key: "grid", label: "Grid", icon: Grid3x3, on: studio.showGrid, set: (v: boolean) => (studio.showGrid = v) },
    { key: "cards", label: "Karten", icon: Image, on: studio.showCards, set: (v: boolean) => (studio.showCards = v) },
    { key: "frustums", label: "Frustums", icon: Camera, on: studio.showFrustums, set: (v: boolean) => (studio.showFrustums = v) },
    { key: "bounds", label: "Hülle", icon: CircleDashed, on: studio.showBounds, set: (v: boolean) => (studio.showBounds = v) },
    { key: "turntable", label: "Turntable", icon: Rotate3d, on: studio.turntable, set: (v: boolean) => (studio.turntable = v) },
  ]);
</script>

<section
  class="relative min-h-0 min-w-0 flex-1 overflow-hidden bg-[#050507]"
  bind:clientWidth={vpW}
  bind:clientHeight={vpH}
  aria-label="3D-Ansicht"
  ondragenter={onDragEnter}
  ondragover={onDragOver}
  ondragleave={onDragLeave}
  ondrop={onDrop}
>
  <div bind:this={host} class="absolute inset-0"></div>

  <!-- Safe frame (Render tab): matte mask outside the output aspect -->
  {#if renderTab && timeline.safeFrame && frame}
    <div class="pointer-events-none absolute inset-0" aria-hidden="true">
      <div class="absolute inset-x-0 top-0 bg-black/65" style:height={`${frame.y}px`}></div>
      <div class="absolute inset-x-0 bottom-0 bg-black/65" style:height={`${frame.y}px`}></div>
      <div class="absolute left-0 bg-black/65" style:top={`${frame.y}px`} style:height={`${frame.h}px`} style:width={`${frame.x}px`}></div>
      <div class="absolute right-0 bg-black/65" style:top={`${frame.y}px`} style:height={`${frame.h}px`} style:width={`${frame.x}px`}></div>
      <div
        class="absolute border border-white/25"
        style:left={`${frame.x}px`}
        style:top={`${frame.y}px`}
        style:width={`${frame.w}px`}
        style:height={`${frame.h}px`}
      >
        <span class="absolute bottom-1.5 right-1.5 rounded-[3px] bg-black/70 px-1.5 py-px font-mono text-[10px] tabular-nums text-zinc-400">
          {timeline.width}×{timeline.height}
        </span>
      </div>
    </div>
  {/if}

  <!-- Camera telemetry + snaps -->
  <div class="pointer-events-none absolute left-3 top-3 flex max-w-[calc(100%-140px)] flex-col gap-2">
    <div class="pointer-events-auto flex items-center gap-px overflow-hidden rounded-md border border-white/10 bg-black/80 text-[12px] backdrop-blur-sm">
      {#each [["Yaw", fmt(studio.pose.yaw_deg, 1) + "°"], ["Pitch", fmt(studio.pose.pitch_deg, 1) + "°"], ["Dist", fmt(studio.pose.distance, 2)], ["FOV", fmt(studio.pose.fov_deg, 1) + "°"]] as [k, v] (k)}
        <div class="flex items-baseline gap-1.5 px-2.5 py-1.5">
          <span class="text-[10px] uppercase tracking-[0.06em] text-zinc-500">{k}</span>
          <span class="min-w-[3.25rem] text-right font-medium tabular-nums text-zinc-100">{v}</span>
        </div>
      {/each}
    </div>
    <div class="pointer-events-auto flex flex-wrap items-center gap-1">
      {#each snaps as s (s.label)}
        <button class={ui.chip} onclick={() => snap(s.pose())}>{s.label}</button>
      {/each}
      <div class="ml-1 flex h-7 items-center gap-2 rounded-md border border-white/10 bg-black/60 px-2.5">
        <span class="text-[10px] uppercase tracking-[0.06em] text-zinc-500">FOV</span>
        <Slider.Root
          type="single"
          value={sliderFov}
          onValueChange={(v) => {
            if (Math.abs(v - sliderFov) > 1e-6) scene?.setFov(v);
          }}
          min={15}
          max={90}
          step={0.5}
          aria-label="Sichtfeld (FOV)"
          class="relative flex h-4 w-28 touch-none select-none items-center"
        >
          <span class="relative h-[3px] w-full grow overflow-hidden rounded-full bg-white/10">
            <Slider.Range class="absolute h-full bg-zinc-300" />
          </span>
          <Slider.Thumb index={0} class="block size-3 rounded-full bg-white outline-none focus-visible:ring-2 focus-visible:ring-white/40" />
        </Slider.Root>
      </div>
    </div>
  </div>

  <!-- Splat status -->
  {#if studio.splat || studio.splatLoading}
    <div class="absolute left-3 top-[88px] flex items-center gap-2 rounded-md border border-white/10 bg-black/80 px-2.5 py-1.5 text-[12px] text-zinc-300">
      {#if studio.splatLoading}
        <LoaderCircle class="size-3.5 animate-spin text-zinc-400" />
        <span>{studio.splatLoading} wird geladen…</span>
      {:else if studio.splat}
        <span class="size-1.5 rounded-full bg-white" aria-hidden="true"></span>
        <span class="max-w-56 truncate">{studio.splat.label}</span>
        {#if studio.splat.numSplats}<span class="tabular-nums text-zinc-500">{studio.splat.numSplats.toLocaleString("de-DE")} Splats</span>{/if}
        {#if studio.splat.kind === "local"}
          <button
            class={cn(ui.ghost, "h-5 px-1.5 text-[11px]", studio.flipLocalPly && "bg-white/[0.08] text-white")}
            aria-pressed={studio.flipLocalPly}
            title="COLMAP-PLY (Y-down) um 180° um X drehen"
            onclick={() => studio.toggleFlip()}>COLMAP → Y-up</button
          >
        {/if}
        <button class={cn(ui.icon, "size-5")} aria-label="Splat-Vorschau entfernen" onclick={() => studio.clearSplat()}>
          <X class="size-3" />
        </button>
      {/if}
    </div>
  {/if}

  <!-- Empty hint -->
  {#if !studio.views.length && !studio.splat && !studio.splatLoading}
    <div class="pointer-events-none absolute inset-0 flex items-center justify-center">
      <div class="flex flex-col items-center gap-2 text-center">
        <Upload class="size-5 text-zinc-600" />
        <p class="text-[13px] text-zinc-400">Bild oder <span class="font-mono text-zinc-300">.ply</span> in die Ansicht ziehen</p>
        <p class="text-[12px] text-zinc-600">Bilder werden an der aktuellen Kameraperspektive platziert</p>
      </div>
    </div>
  {/if}

  <!-- Drop overlay -->
  {#if dragDepth > 0}
    <div class="pointer-events-none absolute inset-3 z-20 flex items-center justify-center rounded-lg border border-dashed border-white/40 bg-black/70">
      <div class="text-center">
        <p class="text-[14px] font-medium text-white">
          {dragKind === "ply" ? ".ply direkt als Vorschau laden" : dragKind === "mixed" ? "Bilder platzieren · .ply anzeigen" : "Bild aus aktueller Perspektive platzieren"}
        </p>
        <p class="mt-1 text-[12px] tabular-nums text-zinc-400">
          Yaw {fmt(studio.pose.yaw_deg, 1)}° · Pitch {fmt(studio.pose.pitch_deg, 1)}° · Dist {fmt(studio.pose.distance, 2)} · FOV {fmt(studio.pose.fov_deg, 1)}°
        </p>
      </div>
    </div>
  {/if}

  <!-- Notice -->
  {#if studio.notice}
    <div class="absolute bottom-20 left-1/2 z-30 -translate-x-1/2" role="status" aria-live="polite">
      <div
        class={cn(
          "rounded-md border px-3 py-1.5 text-[12px]",
          studio.notice.kind === "error" ? "border-red-500/30 bg-[#140a0a] text-red-200" : "border-white/10 bg-[#111114] text-zinc-200",
        )}
      >
        {studio.notice.text}
      </div>
    </div>
  {/if}

  <!-- Bottom dock (hidden on the Render tab: the timeline dock takes over) -->
  <div class={cn("pointer-events-none absolute inset-x-3 bottom-3 z-10 flex justify-center", renderTab && "hidden")}>
    <div class="pointer-events-auto flex max-w-full items-center gap-2 overflow-x-auto rounded-lg border border-white/10 bg-[#09090b]/95 p-1.5 backdrop-blur-sm">
      <button class={ui.primary} onclick={() => imageInput.click()} disabled={!studio.online || !!studio.busy}>
        <ImagePlus class="size-3.5" /> Bild aus Perspektive laden
      </button>
      <button class={cn(ui.icon, "size-8")} aria-label="Lokale .ply-Datei öffnen" title="Lokale .ply öffnen" onclick={() => plyInput.click()}>
        <FileBox class="size-4" />
      </button>

      {#if studio.views.length}
        <div class="h-5 w-px bg-white/10"></div>
        <div class="flex items-center gap-1">
          {#each studio.views as v, i (v.id)}
            <button
              class={cn(ui.chip, studio.activeViewId === v.id && ui.chipActive, !v.visible && "opacity-40")}
              onclick={() => studio.flyToView(v.id)}
              onmouseenter={() => (studio.hoverViewId = v.id)}
              onmouseleave={() => (studio.hoverViewId = null)}
              title={`${v.name} anfliegen`}
            >
              <span class="text-zinc-500">{i + 1}</span>
              <span class="max-w-20 truncate">{v.name}</span>
              <span class="text-zinc-500">{fmt(v.yaw_deg, 0)}°</span>
            </button>
          {/each}
        </div>
      {/if}

      <div class="h-5 w-px bg-white/10"></div>
      <div class="flex items-center gap-0.5">
        {#each toggles as t (t.key)}
          {@const Icon = t.icon}
          <button
            class={cn(ui.ghost, "h-7 px-2 text-[12px]", t.on && "bg-white/[0.08] text-white")}
            aria-pressed={t.on}
            onclick={() => t.set(!t.on)}
          >
            <Icon class="size-3.5" />{t.label}
          </button>
        {/each}
      </div>
    </div>
  </div>

  <input
    bind:this={imageInput}
    type="file"
    accept="image/png,image/jpeg,image/webp,image/heic,image/heif,.png,.jpg,.jpeg,.webp,.heic,.heif"
    multiple
    class="hidden"
    onchange={(e) => {
      handleFiles(e.currentTarget.files);
      e.currentTarget.value = "";
    }}
  />
  <input
    bind:this={plyInput}
    type="file"
    accept=".ply"
    class="hidden"
    onchange={(e) => {
      handleFiles(e.currentTarget.files);
      e.currentTarget.value = "";
    }}
  />
</section>
