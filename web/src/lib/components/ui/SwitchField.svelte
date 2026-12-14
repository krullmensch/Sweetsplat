<script lang="ts">
  import { Switch } from "bits-ui";
  import { cn } from "../../utils";

  let {
    label,
    checked = $bindable(),
    compact = false,
    disabled = false,
  }: { label: string; checked: boolean; compact?: boolean; disabled?: boolean } = $props();

  const id = `sw-${Math.random().toString(36).slice(2, 9)}`;
</script>

<div class={cn("flex items-center gap-2", compact ? "" : "justify-between")}>
  <label for={id} class={cn("cursor-pointer select-none text-zinc-300", compact ? "text-[12px]" : "text-[13px]")}>{label}</label>
  <Switch.Root
    {id}
    {checked}
    onCheckedChange={(v) => (checked = v)}
    {disabled}
    class="peer inline-flex h-[18px] w-[30px] shrink-0 cursor-pointer items-center rounded-full border border-white/10 bg-zinc-800 px-[2px] transition-colors data-[state=checked]:bg-white data-[disabled]:opacity-40 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/30"
  >
    <Switch.Thumb
      class="pointer-events-none block size-3 rounded-full bg-zinc-400 transition-transform data-[state=checked]:translate-x-3 data-[state=checked]:bg-black"
    />
  </Switch.Root>
</div>
