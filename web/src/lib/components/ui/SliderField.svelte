<script lang="ts">
  import { Slider } from "bits-ui";
  import { ui } from "../../utils";

  let {
    label,
    value = $bindable(),
    min,
    max,
    step = 1,
    format = (v: number) => String(v),
    disabled = false,
  }: {
    label: string;
    value: number;
    min: number;
    max: number;
    step?: number;
    format?: (v: number) => string;
    disabled?: boolean;
  } = $props();
</script>

<div class="flex flex-col gap-2">
  <div class="flex items-center justify-between">
    <span class={ui.label}>{label}</span>
    <span class="text-[12px] tabular-nums text-zinc-200">{format(value)}</span>
  </div>
  <Slider.Root
    type="single"
    {value}
    onValueChange={(v) => (value = v)}
    {min}
    {max}
    {step}
    {disabled}
    aria-label={label}
    class="relative flex h-4 w-full touch-none select-none items-center data-[disabled]:opacity-40"
  >
    <span class="relative h-[3px] w-full grow overflow-hidden rounded-full bg-white/10">
      <Slider.Range class="absolute h-full bg-zinc-200" />
    </span>
    <Slider.Thumb
      index={0}
      class="block size-3.5 rounded-full border border-black bg-white shadow outline-none transition-transform hover:scale-110 focus-visible:ring-2 focus-visible:ring-white/40"
    />
  </Slider.Root>
</div>
