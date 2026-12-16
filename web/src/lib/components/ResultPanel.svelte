<script lang="ts">
  import { Dialog } from "bits-ui";
  import { FileDown, Maximize, X, Images } from "lucide-svelte";
  import { studio } from "../state/studio.svelte";
  import { cn, fmt, ui } from "../utils";

  let lightbox = $state<{ url: string; label: string } | null>(null);
  let open = $state(false);
  let broken = $state<Record<string, boolean>>({});

  const done = $derived(studio.job?.status === "done" && !!studio.jobId);
  const rows = $derived(studio.perViewMetrics);
  const previews = $derived(studio.previews);
  const sweetSpots = $derived(studio.quality?.sweet_spots ?? []);

  function link(name: string, coord?: "yup" | "colmap"): string {
    return studio.artifactUrl(name, coord);
  }

  function avg(key: "psnr" | "ssim" | "mask_iou" | "bg_leak"): number | null {
    const vals = rows.map((r) => r[key]).filter((v): v is number => v !== null);
    return vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : null;
  }

  function openPreview(url: string, label: string) {
    lightbox = { url, label };
    open = true;
  }
</script>

<div class="flex flex-col gap-5 p-4">
  {#if !done && !rows.length}
    <div class="flex flex-col items-center gap-3 px-4 py-10 text-center">
      <div class="flex size-10 items-center justify-center rounded-lg border border-white/10 bg-[#111114]">
        <Images class="size-4 text-zinc-400" />
      </div>
      <p class="text-[13px] font-medium text-zinc-100">Noch kein Ergebnis</p>
      <p class="text-[12px] leading-relaxed text-zinc-500">Nach dem Training erscheinen hier Qualitätsmetriken, Downloads und Vorschaubilder.</p>
      <button class={cn(ui.secondary, "mt-1")} onclick={() => (studio.tab = "training")}>Zum Training</button>
    </div>
  {/if}

  {#if rows.length}
    <section class="flex flex-col gap-2">
      <span class={ui.label}>Qualität pro Ansicht{!studio.jobId && studio.demo ? " · Demo" : ""}</span>
      <div class="overflow-hidden rounded-md border border-white/10">
        <table class="w-full text-[12px] tabular-nums">
          <thead class="bg-[#111114] text-[10px] uppercase tracking-[0.06em] text-zinc-500">
            <tr>
              <th class="px-2 py-1.5 text-left font-medium">Ansicht</th>
              <th class="px-2 py-1.5 text-right font-medium">PSNR</th>
              <th class="px-2 py-1.5 text-right font-medium">SSIM</th>
              <th class="px-2 py-1.5 text-right font-medium">Mask-IoU</th>
              <th class="px-2 py-1.5 text-right font-medium">BG-Leak</th>
            </tr>
          </thead>
          <tbody>
            {#each rows as r (r.name)}
              <tr class="border-t border-white/[0.06] text-zinc-200">
                <td class="max-w-24 truncate px-2 py-1.5 text-zinc-300">{r.name}</td>
                <td class="px-2 py-1.5 text-right">{fmt(r.psnr, 2)}</td>
                <td class="px-2 py-1.5 text-right">{fmt(r.ssim, 3)}</td>
                <td class="px-2 py-1.5 text-right">{fmt(r.mask_iou, 3)}</td>
                <td class="px-2 py-1.5 text-right">{fmt(r.bg_leak, 3)}</td>
              </tr>
            {/each}
          </tbody>
          {#if rows.length > 1}
            <tfoot>
              <tr class="border-t border-white/10 bg-[#111114] font-medium text-zinc-50">
                <td class="px-2 py-1.5 text-zinc-400">Mittel</td>
                <td class="px-2 py-1.5 text-right">{fmt(avg("psnr"), 2)}</td>
                <td class="px-2 py-1.5 text-right">{fmt(avg("ssim"), 3)}</td>
                <td class="px-2 py-1.5 text-right">{fmt(avg("mask_iou"), 3)}</td>
                <td class="px-2 py-1.5 text-right">{fmt(avg("bg_leak"), 3)}</td>
              </tr>
            </tfoot>
          {/if}
        </table>
      </div>
    </section>
  {/if}

  {#if sweetSpots.length}
    <section class="flex flex-col gap-2">
      <span class={ui.label}>Sweet Spot</span>
      <p class="text-[11px] leading-relaxed text-zinc-500">
        Winkelbereich, in dem das Bild erkennbar bleibt (Fläche unter der Sichtbarkeitskurve). Kleiner heißt: Das Bild erscheint nur an seinem Winkel.
      </p>
      <div class="overflow-hidden rounded-md border border-white/10">
        <table class="w-full text-[12px] tabular-nums">
          <thead class="bg-[#111114] text-[10px] uppercase tracking-[0.06em] text-zinc-500">
            <tr>
              <th class="px-2 py-1.5 text-left font-medium">Ansicht</th>
              <th class="px-2 py-1.5 text-right font-medium">Breite</th>
              <th class="px-2 py-1.5 text-right font-medium" title="Anteil der Breite zur negativen Drehrichtung">−</th>
              <th class="px-2 py-1.5 text-right font-medium" title="Anteil der Breite zur positiven Drehrichtung">+</th>
            </tr>
          </thead>
          <tbody>
            {#each sweetSpots as s (s.name)}
              <tr class="border-t border-white/[0.06] text-zinc-200">
                <td class="max-w-24 truncate px-2 py-1.5 text-zinc-300">{s.name}</td>
                {#if s.reliable}
                  <td class="px-2 py-1.5 text-right">{fmt(s.effective_width_deg, 0)}°</td>
                  <td class="px-2 py-1.5 text-right text-zinc-400">{fmt(s.effective_half_width_minus_deg, 0)}°</td>
                  <td class="px-2 py-1.5 text-right text-zinc-400">{fmt(s.effective_half_width_plus_deg, 0)}°</td>
                {:else}
                  <td colspan="3" class="px-2 py-1.5 text-right text-zinc-500">zu wenig Struktur</td>
                {/if}
              </tr>
            {/each}
          </tbody>
        </table>
      </div>
    </section>
  {/if}

  {#if done}
    <section class="flex flex-col gap-2">
      <span class={ui.label}>Downloads</span>
      <div class="grid grid-cols-2 gap-2">
        <a class={ui.primary} href={link("scene.ply")} download="scene.ply"><FileDown class="size-3.5" /> scene.ply</a>
        <a class={ui.secondary} href={link("cameras.json")} download="cameras.json"><FileDown class="size-3.5" /> cameras.json</a>
      </div>
      <a class="text-[11px] text-zinc-500 underline-offset-2 hover:text-zinc-300 hover:underline" href={link("scene.ply", "yup")} download="scene_yup.ply">
        scene.ply in Y-up (für three.js / Spark)
      </a>
    </section>

    <section class="flex flex-col gap-2">
      <span class={ui.label}>Vorschau</span>
      <div class="grid grid-cols-1 gap-2">
        {#each previews as p (p.name)}
          {@const url = p.url}
          {#if !broken[p.name]}
            <button
              class="group relative overflow-hidden rounded-md border border-white/10 bg-black text-left transition-colors hover:border-white/25"
              onclick={() => openPreview(url, p.label)}
              aria-label={`${p.label} vergrößern`}
            >
              <img
                src={url}
                alt={p.label}
                class="max-h-40 w-full object-contain"
                loading="lazy"
                onerror={() => (broken = { ...broken, [p.name]: true })}
              />
              <span class="absolute inset-x-0 bottom-0 flex items-center justify-between bg-black/80 px-2 py-1 text-[11px] text-zinc-300">
                {p.label}
                <Maximize class="size-3 text-zinc-500 group-hover:text-zinc-200" />
              </span>
            </button>
          {/if}
        {/each}
      </div>
    </section>
  {/if}
</div>

<Dialog.Root bind:open>
  <Dialog.Portal>
    <Dialog.Overlay class="fixed inset-0 z-50 bg-black/85" />
    <Dialog.Content
      class="fixed left-1/2 top-1/2 z-50 flex max-h-[calc(100dvh-48px)] w-[min(1200px,calc(100vw-32px))] -translate-x-1/2 -translate-y-1/2 flex-col overflow-hidden rounded-lg border border-white/10 bg-[#09090b] outline-none"
    >
      <div class="flex h-11 shrink-0 items-center justify-between border-b border-white/10 px-3">
        <Dialog.Title class="text-[13px] font-medium text-zinc-100">{lightbox?.label}</Dialog.Title>
        <div class="flex items-center gap-1">
          {#if lightbox}
            <a class={cn(ui.ghost, "h-7 text-[12px]")} href={lightbox.url} download><FileDown class="size-3.5" /> Download</a>
          {/if}
          <Dialog.Close class={ui.icon} aria-label="Schließen"><X class="size-4" /></Dialog.Close>
        </div>
      </div>
      <div class="flex min-h-0 flex-1 items-center justify-center bg-black p-3">
        {#if lightbox}
          <img src={lightbox.url} alt={lightbox.label} class="max-h-[calc(100dvh-120px)] max-w-full object-contain" />
        {/if}
      </div>
    </Dialog.Content>
  </Dialog.Portal>
</Dialog.Root>
