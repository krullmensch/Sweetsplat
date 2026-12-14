<script lang="ts">
  import { onMount, untrack } from "svelte";
  import Header from "./lib/components/Header.svelte";
  import Viewport from "./lib/components/Viewport.svelte";
  import Inspector from "./lib/components/Inspector.svelte";
  import TimelineDock from "./lib/components/TimelineDock.svelte";
  import { studio } from "./lib/state/studio.svelte";
  import { timeline } from "./lib/state/timeline.svelte";

  onMount(() => {
    let t: ReturnType<typeof setInterval> | undefined;
    void studio.initEngine().then(() => {
      // Only the server engine needs periodic health checks; the browser engine never polls.
      if (studio.engineKind === "server") t = setInterval(() => void studio.refreshHealth(), 10_000);
    });
    return () => {
      clearInterval(t);
      timeline.dispose();
      studio.dispose();
    };
  });

  // Entering the Render tab seeds an empty timeline; leaving it stops playback.
  $effect(() => {
    const render = studio.tab === "render";
    untrack(() => (render ? timeline.ensureInitialized() : timeline.pause()));
  });
</script>

<div class="flex h-dvh flex-col overflow-hidden bg-black text-zinc-50">
  <Header />
  <main class="flex min-h-0 flex-1">
    <div class="flex min-w-0 flex-1 flex-col">
      <Viewport />
      {#if studio.tab === "render"}<TimelineDock />{/if}
    </div>
    <Inspector />
  </main>
</div>
