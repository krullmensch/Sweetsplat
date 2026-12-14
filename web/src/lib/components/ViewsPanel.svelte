<script lang="ts">
  import { AlertDialog } from "bits-ui";
  import { Crosshair, Eye, EyeOff, Trash2, Camera, ImagePlus, Plane, Rotate3d } from "lucide-svelte";
  import { studio } from "../state/studio.svelte";
  import { wrap360 } from "../scene/cameraMath";
  import NumberInput from "./ui/NumberInput.svelte";
  import { cn, fmt, ui } from "../utils";

  let confirmOpen = $state(false);
</script>

{#if !studio.views.length}
  <div class="flex flex-col items-center gap-4 px-6 py-12 text-center">
    <div class="flex size-10 items-center justify-center rounded-lg border border-white/10 bg-[#111114]">
      <ImagePlus class="size-4 text-zinc-400" />
    </div>
    <div class="space-y-1.5">
      <p class="text-[13px] font-medium text-zinc-100">Noch keine Ansichten</p>
      <p class="text-[12px] leading-relaxed text-zinc-500">
        Kamera in der 3D-Ansicht ausrichten und ein Bild hineinziehen. Es wird genau aus dieser Perspektive platziert.
      </p>
    </div>
    <button class={ui.primary} onclick={() => studio.loadDemo()} disabled={!studio.online || !!studio.busy}>
      3-Früchte-Demo laden
    </button>
    {#if !studio.online && studio.healthChecked}
      <p class="text-[11px] leading-relaxed text-zinc-600">{studio.status?.problem}</p>
    {/if}
  </div>
{:else}
  <div class="flex items-center gap-1.5 border-b border-white/10 px-3 py-2">
    <button class={cn(ui.secondary, "h-7 px-2.5 text-[12px]")} onclick={() => studio.distributeEvenly()}>
      <Rotate3d class="size-3.5" /> Gleichmäßig verteilen (360°/{studio.views.length})
    </button>
    <AlertDialog.Root bind:open={confirmOpen}>
      <AlertDialog.Trigger class={cn(ui.ghost, "ml-auto h-7 px-2 text-[12px]")}>Alle leeren</AlertDialog.Trigger>
      <AlertDialog.Portal>
        <AlertDialog.Overlay class="fixed inset-0 z-50 bg-black/70" />
        <AlertDialog.Content
          class="fixed left-1/2 top-1/2 z-50 w-[min(400px,calc(100vw-32px))] -translate-x-1/2 -translate-y-1/2 rounded-lg border border-white/10 bg-[#09090b] p-5 shadow-2xl shadow-black outline-none"
        >
          <AlertDialog.Title class="text-[15px] font-semibold text-zinc-50">Alle Ansichten entfernen?</AlertDialog.Title>
          <AlertDialog.Description class="mt-2 text-[13px] leading-relaxed text-zinc-400">
            {studio.views.length} platzierte Ansichten werden aus dem Projekt entfernt. {studio.engineKind === "browser" ? "Die Bilder bleiben lokal in deinem Browser." : "Hochgeladene Dateien bleiben auf dem Server."}
          </AlertDialog.Description>
          <div class="mt-5 flex justify-end gap-2">
            <AlertDialog.Cancel class={ui.secondary}>Abbrechen</AlertDialog.Cancel>
            <AlertDialog.Action
              class={ui.primary}
              onclick={() => {
                studio.clearViews();
                confirmOpen = false;
              }}>Alle leeren</AlertDialog.Action
            >
          </div>
        </AlertDialog.Content>
      </AlertDialog.Portal>
    </AlertDialog.Root>
  </div>

  <ul class="flex flex-col">
    {#each studio.views as v, i (v.id)}
      {@const active = studio.activeViewId === v.id}
      {@const cov = studio.coverageFor(v, i)}
      <li
        class={cn(
          "border-b border-white/[0.06] px-3 py-3 transition-colors",
          active ? "bg-white/[0.04]" : studio.hoverViewId === v.id ? "bg-white/[0.02]" : "",
        )}
        onmouseenter={() => (studio.hoverViewId = v.id)}
        onmouseleave={() => (studio.hoverViewId = null)}
      >
        <div class="flex gap-3">
          <button
            class={cn(
              "relative size-14 shrink-0 overflow-hidden rounded-md border bg-[#111114]",
              active ? "border-white/50" : "border-white/10",
            )}
            onclick={() => (studio.activeViewId = active ? null : v.id)}
            aria-label={`${v.name} auswählen`}
          >
            <img src={v.url} alt="" class={cn("size-full object-contain", !v.visible && "opacity-30")} loading="lazy" />
            <span class="absolute left-0.5 top-0.5 rounded bg-black/80 px-1 text-[10px] tabular-nums text-zinc-300">{i + 1}</span>
          </button>
          <div class="min-w-0 flex-1">
            <div class="flex items-center gap-1">
              <input
                class="h-6 min-w-0 flex-1 rounded border border-transparent bg-transparent px-1 text-[13px] font-medium text-zinc-100 outline-none hover:border-white/10 focus:border-white/30 focus:bg-black"
                value={v.name}
                aria-label="Name der Ansicht"
                onchange={(e) => studio.updateView(v.id, { name: e.currentTarget.value.trim() || v.name })}
              />
              <button
                class={ui.icon}
                aria-label={v.visible ? "Ansicht ausblenden" : "Ansicht einblenden"}
                title={v.visible ? "Ausblenden (nicht trainieren)" : "Einblenden"}
                onclick={() => studio.updateView(v.id, { visible: !v.visible })}
              >
                {#if v.visible}<Eye class="size-3.5" />{:else}<EyeOff class="size-3.5" />{/if}
              </button>
              <button class={cn(ui.icon, "hover:text-red-300")} aria-label="Ansicht löschen" onclick={() => studio.removeView(v.id)}>
                <Trash2 class="size-3.5" />
              </button>
            </div>
            <p class="mt-0.5 px-1 text-[11px] tabular-nums text-zinc-500">
              {fmt(v.yaw_deg, 1)}° · {fmt(v.pitch_deg, 1)}° · d {fmt(v.distance, 2)} · {fmt(v.fov_deg, 1)}°
              <span class="text-zinc-600">· {v.width}×{v.height}{v.has_alpha ? " · α" : ""}</span>
            </p>
            {#if cov !== null}
              <span
                class={cn(
                  "mt-1 ml-1 inline-flex items-center rounded border px-1.5 py-px text-[10px] tabular-nums",
                  cov >= 90 ? "border-white/15 text-zinc-200" : cov >= 70 ? "border-amber-400/25 text-amber-200/90" : "border-red-400/30 text-red-200/90",
                )}
                title="Visual-Hull-Abdeckung dieser Ansicht"
              >
                VH {fmt(cov, 1)}%
              </span>
            {/if}
          </div>
        </div>

        {#if active}
          <div class="mt-3 grid grid-cols-4 gap-1.5">
            <NumberInput label="Yaw" value={v.yaw_deg} step={1} digits={1} suffix="°" onchange={(x) => studio.updateView(v.id, { yaw_deg: wrap360(x) })} />
            <NumberInput label="Pitch" value={v.pitch_deg} step={1} min={-89.5} max={89.5} digits={1} suffix="°" onchange={(x) => studio.updateView(v.id, { pitch_deg: x })} />
            <NumberInput label="Dist" value={v.distance} step={0.05} min={0.3} max={12} digits={2} onchange={(x) => studio.updateView(v.id, { distance: x })} />
            <NumberInput label="FOV" value={v.fov_deg} step={0.5} min={10} max={100} digits={1} suffix="°" onchange={(x) => studio.updateView(v.id, { fov_deg: x })} />
          </div>
          <div class="mt-1.5 grid grid-cols-[1fr_auto] items-end gap-1.5">
            <NumberInput label="Gewicht" value={v.weight} step={0.1} min={0} max={10} digits={2} onchange={(x) => studio.updateView(v.id, { weight: x })} />
            <span class="pb-1.5 text-[10px] text-zinc-600">↑↓ · ⇧ ×10 · ⌥ ×0.1</span>
          </div>
        {/if}

        <div class="mt-2.5 flex gap-1.5">
          <button class={cn(ui.secondary, "h-7 flex-1 px-2 text-[12px]")} onclick={() => studio.flyToView(v.id)}>
            <Plane class="size-3.5" /> Anfliegen
          </button>
          <button class={cn(ui.secondary, "h-7 flex-1 px-2 text-[12px]")} onclick={() => studio.takeCameraPose(v.id)}>
            <Camera class="size-3.5" /> Aus Kamera übernehmen
          </button>
          {#if !active}
            <button class={cn(ui.icon, "size-7")} aria-label="Pose fein einstellen" title="Pose fein einstellen" onclick={() => (studio.activeViewId = v.id)}>
              <Crosshair class="size-3.5" />
            </button>
          {/if}
        </div>
      </li>
    {/each}
  </ul>
{/if}
