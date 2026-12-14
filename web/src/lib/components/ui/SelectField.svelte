<script lang="ts" generics="T extends string">
  import { Select } from "bits-ui";
  import { Check, ChevronDown } from "lucide-svelte";
  import { cn, ui } from "../../utils";

  interface Item {
    value: T;
    label: string;
    hint?: string;
  }

  let {
    label,
    value = $bindable(),
    items,
    disabled = false,
  }: { label: string; value: T; items: Item[]; disabled?: boolean } = $props();

  const selected = $derived(items.find((i) => i.value === value));
</script>

<div class="flex flex-col gap-1.5">
  <span class={ui.label}>{label}</span>
  <Select.Root
    type="single"
    {value}
    onValueChange={(v) => (value = v as T)}
    items={items.map((i) => ({ value: i.value, label: i.label }))}
    {disabled}
  >
    <Select.Trigger
      aria-label={label}
      class="flex h-8 w-full items-center justify-between rounded-md border border-white/10 bg-black px-2.5 text-[13px] text-zinc-100 outline-none transition-colors hover:border-white/20 focus-visible:border-white/30 data-[disabled]:opacity-40"
    >
      <span class="truncate">{selected?.label ?? value}</span>
      <ChevronDown class="size-3.5 text-zinc-500" />
    </Select.Trigger>
    <Select.Portal>
      <Select.Content
        sideOffset={4}
        class="z-50 min-w-[var(--bits-select-anchor-width)] rounded-md border border-white/10 bg-[#111114] p-1 shadow-xl shadow-black/60 outline-none"
      >
        <Select.Viewport>
          {#each items as item (item.value)}
            <Select.Item
              value={item.value}
              label={item.label}
              class="flex cursor-pointer select-none items-center justify-between gap-3 rounded px-2 py-1.5 text-[13px] text-zinc-300 outline-none data-[highlighted]:bg-white/[0.08] data-[highlighted]:text-white"
            >
              {#snippet children({ selected: isSelected })}
                <span class="flex flex-col">
                  <span>{item.label}</span>
                  {#if item.hint}<span class="text-[11px] text-zinc-500">{item.hint}</span>{/if}
                </span>
                <Check class={cn("size-3.5", isSelected ? "opacity-100" : "opacity-0")} />
              {/snippet}
            </Select.Item>
          {/each}
        </Select.Viewport>
      </Select.Content>
    </Select.Portal>
  </Select.Root>
</div>
