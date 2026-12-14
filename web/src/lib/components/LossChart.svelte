<script lang="ts">
  import type { HistoryPoint } from "../api/client";
  import { fmt } from "../utils";

  let { history, totalSteps }: { history: HistoryPoint[]; totalSteps?: number | null } = $props();

  const W = 300;
  const H = 96;
  const PAD = { l: 4, r: 4, t: 6, b: 6 };

  const series = $derived.by(() => {
    const pts = history.filter((p) => typeof p.step === "number");
    const loss = pts.filter((p) => typeof p.loss === "number" && Number.isFinite(p.loss)) as (HistoryPoint & { loss: number })[];
    const recon = pts.filter((p) => typeof p.recon === "number" && Number.isFinite(p.recon)) as (HistoryPoint & { recon: number })[];
    const maxStep = Math.max(totalSteps ?? 0, ...pts.map((p) => p.step), 1);
    const values = [...loss.map((p) => p.loss), ...recon.map((p) => p.recon)].filter((v) => v > 0);
    // Log scale: loss spans orders of magnitude during densification.
    const lo = values.length ? Math.log10(Math.min(...values)) : 0;
    const hi = values.length ? Math.log10(Math.max(...values)) : 1;
    const span = Math.max(1e-6, hi - lo);
    const x = (s: number) => PAD.l + (s / maxStep) * (W - PAD.l - PAD.r);
    const y = (v: number) => PAD.t + (1 - (Math.log10(Math.max(v, 1e-12)) - lo) / span) * (H - PAD.t - PAD.b);
    const path = (arr: { step: number; v: number }[]) =>
      arr.map((p, i) => `${i ? "L" : "M"}${x(p.step).toFixed(1)},${y(p.v).toFixed(1)}`).join("");
    return {
      loss: path(loss.map((p) => ({ step: p.step, v: p.loss }))),
      recon: path(recon.map((p) => ({ step: p.step, v: p.recon }))),
      last: loss[loss.length - 1]?.loss ?? null,
      lastRecon: recon[recon.length - 1]?.recon ?? null,
      min: loss.length ? Math.min(...loss.map((p) => p.loss)) : null,
      hasData: loss.length > 1 || recon.length > 1,
    };
  });
</script>

<div class="rounded-md border border-white/10 bg-black p-2.5">
  <div class="mb-2 flex items-center justify-between text-[11px]">
    <span class="uppercase tracking-[0.06em] text-zinc-500">Loss (log)</span>
    <span class="flex items-center gap-3 tabular-nums">
      <span class="flex items-center gap-1 text-zinc-200"><span class="h-px w-3 bg-zinc-100"></span>{fmt(series.last, 4)}</span>
      {#if series.recon}
        <span class="flex items-center gap-1 text-zinc-500"><span class="h-px w-3 border-t border-dashed border-zinc-500"></span>Recon {fmt(series.lastRecon, 4)}</span>
      {/if}
    </span>
  </div>
  <svg viewBox={`0 0 ${W} ${H}`} class="h-24 w-full" preserveAspectRatio="none" role="img" aria-label="Verlauf der Trainings-Loss">
    {#each [0.25, 0.5, 0.75] as g (g)}
      <line x1="0" x2={W} y1={H * g} y2={H * g} stroke="rgba(255,255,255,0.05)" stroke-width="1" vector-effect="non-scaling-stroke" />
    {/each}
    {#if series.hasData}
      {#if series.recon}
        <path d={series.recon} fill="none" stroke="#71717a" stroke-width="1" stroke-dasharray="3 3" vector-effect="non-scaling-stroke" />
      {/if}
      <path d={series.loss} fill="none" stroke="#fafafa" stroke-width="1.25" vector-effect="non-scaling-stroke" stroke-linejoin="round" />
    {:else}
      <text x={W / 2} y={H / 2 + 4} text-anchor="middle" fill="#52525b" font-size="11">Wartet auf erste Schritte…</text>
    {/if}
  </svg>
  {#if series.min !== null}
    <p class="mt-1 text-right text-[10px] tabular-nums text-zinc-600">min {fmt(series.min, 4)}</p>
  {/if}
</div>
