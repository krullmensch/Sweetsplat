<script lang="ts">
  import { Download, Cpu, WifiOff, LoaderCircle, FlaskConical } from "lucide-svelte";
  import { studio } from "../state/studio.svelte";
  import { cn, ui } from "../utils";
</script>

<header class="flex h-12 shrink-0 items-center gap-3 border-b border-white/10 bg-black px-4">
  <div class="flex items-center gap-2.5">
    <span class="size-2.5 rounded-[3px] bg-white" aria-hidden="true"></span>
    <h1 class="text-[13px] font-semibold tracking-tight text-zinc-50">
      Sweetsplat <span class="text-zinc-600">·</span> <span class="font-medium text-zinc-300">Multi-View 3DGS</span>
    </h1>
  </div>

  <div class="ml-2">
    {#if !studio.healthChecked}
      <span class="inline-flex h-6 items-center gap-1.5 rounded-full border border-white/10 px-2.5 text-[11px] text-zinc-500">
        <LoaderCircle class="size-3 animate-spin" /> Engine…
      </span>
    {:else if studio.status?.ok && studio.status.mock}
      <span
        class="inline-flex h-6 max-w-72 items-center gap-1.5 rounded-full border border-amber-400/30 bg-amber-400/10 px-2.5 text-[11px] text-amber-200"
        title={studio.status.detail}
      >
        <FlaskConical class="size-3 shrink-0" />
        <span class="truncate font-medium">{studio.status.label}</span>
      </span>
    {:else if studio.status?.ok}
      <span
        class="inline-flex h-6 max-w-72 items-center gap-1.5 rounded-full border border-white/10 bg-[#111114] px-2.5 text-[11px] text-zinc-300"
        title={studio.status.detail}
      >
        <span class="size-1.5 shrink-0 rounded-full bg-emerald-400/90" aria-hidden="true"></span>
        <Cpu class="size-3 shrink-0" />
        <span class="truncate font-medium tabular-nums">{studio.status?.label}</span>
      </span>
    {:else}
      <span
        class="inline-flex h-6 max-w-96 items-center gap-1.5 rounded-full border border-white/10 px-2.5 text-[11px] text-zinc-400"
        title={studio.status?.detail}
      >
        <WifiOff class="size-3 shrink-0" /> <span class="truncate">{studio.status?.label ?? "Engine nicht verfügbar"}</span>
      </span>
    {/if}
  </div>

  <div class="ml-auto flex items-center gap-2">
    {#if studio.busy}
      <span class="hidden items-center gap-1.5 text-[12px] text-zinc-500 md:inline-flex">
        <LoaderCircle class="size-3.5 animate-spin" />{studio.busy}
      </span>
    {/if}
    <button class={ui.secondary} onclick={() => studio.loadDemo()} disabled={!studio.online || !!studio.busy}>
      3-Früchte-Demo
    </button>
    {#if studio.exportPlyUrl}
      <a class={ui.primary} href={studio.exportPlyUrl} download="scene.ply">
        <Download class="size-3.5" /> PLY exportieren
      </a>
    {:else}
      <button class={cn(ui.primary)} disabled title="Noch kein Modell vorhanden">
        <Download class="size-3.5" /> PLY exportieren
      </button>
    {/if}
  </div>
</header>
