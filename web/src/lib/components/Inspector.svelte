<script lang="ts">
  import { Tabs } from "bits-ui";
  import { studio, type InspectorTab } from "../state/studio.svelte";
  import ViewsPanel from "./ViewsPanel.svelte";
  import TrainingPanel from "./TrainingPanel.svelte";
  import ResultPanel from "./ResultPanel.svelte";
  import RenderPanel from "./RenderPanel.svelte";
  import { timeline } from "../state/timeline.svelte";

  const tabs: { value: InspectorTab; label: string }[] = [
    { value: "views", label: "Ansichten" },
    { value: "training", label: "Training" },
    { value: "result", label: "Ergebnis" },
    { value: "render", label: "Render" },
  ];
</script>

<aside class="flex w-[348px] shrink-0 flex-col border-l border-white/10 bg-zinc-950">
  <Tabs.Root value={studio.tab} onValueChange={(v) => (studio.tab = v as InspectorTab)} class="flex min-h-0 flex-1 flex-col">
    <Tabs.List class="grid shrink-0 grid-cols-4 gap-1 border-b border-white/10 p-2">
      {#each tabs as t (t.value)}
        <Tabs.Trigger
          value={t.value}
          class="relative h-7 rounded-md text-[12px] font-medium text-zinc-500 outline-none transition-colors hover:text-zinc-200 focus-visible:ring-2 focus-visible:ring-white/30 data-[state=active]:bg-white/[0.08] data-[state=active]:text-white"
        >
          {t.label}
          {#if t.value === "views" && studio.views.length}
            <span class="ml-1 tabular-nums text-zinc-500">{studio.views.length}</span>
          {:else if t.value === "training" && studio.running}
            <span class="ml-1 tabular-nums text-zinc-400">{Math.round(studio.progress * 100)}%</span>
          {:else if t.value === "render" && timeline.rendering}
            <span class="ml-1 tabular-nums text-zinc-400">{Math.round((timeline.renderJob?.progress ?? 0) * 100)}%</span>
          {/if}
        </Tabs.Trigger>
      {/each}
    </Tabs.List>
    <Tabs.Content value="views" class="min-h-0 flex-1 overflow-y-auto outline-none"><ViewsPanel /></Tabs.Content>
    <Tabs.Content value="training" class="min-h-0 flex-1 overflow-y-auto outline-none"><TrainingPanel /></Tabs.Content>
    <Tabs.Content value="result" class="min-h-0 flex-1 overflow-y-auto outline-none"><ResultPanel /></Tabs.Content>
    <Tabs.Content value="render" class="min-h-0 flex-1 overflow-y-auto outline-none"><RenderPanel /></Tabs.Content>
  </Tabs.Root>
</aside>
