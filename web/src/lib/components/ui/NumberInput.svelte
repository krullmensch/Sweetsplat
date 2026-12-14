<script lang="ts">
  import { ui } from "../../utils";

  let {
    label,
    value,
    step = 1,
    min,
    max,
    digits = 1,
    suffix = "",
    onchange,
  }: {
    label: string;
    value: number;
    step?: number;
    min?: number;
    max?: number;
    digits?: number;
    suffix?: string;
    onchange: (v: number) => void;
  } = $props();

  function commit(raw: string) {
    let v = Number(raw.replace(",", "."));
    if (!Number.isFinite(v)) return;
    if (min !== undefined) v = Math.max(min, v);
    if (max !== undefined) v = Math.min(max, v);
    onchange(v);
  }

  function nudge(e: KeyboardEvent) {
    if (e.key !== "ArrowUp" && e.key !== "ArrowDown") return;
    e.preventDefault();
    const k = (e.shiftKey ? 10 : e.altKey ? 0.1 : 1) * step * (e.key === "ArrowUp" ? 1 : -1);
    commit(String(value + k));
  }
</script>

<label class="flex flex-col gap-1">
  <span class="text-[10px] uppercase tracking-[0.06em] text-zinc-500">{label}</span>
  <span class="relative">
    <input
      type="number"
      class={ui.input}
      value={value.toFixed(digits)}
      {step}
      {min}
      {max}
      aria-label={label}
      onchange={(e) => commit(e.currentTarget.value)}
      onkeydown={nudge}
    />
    {#if suffix}<span class="pointer-events-none absolute right-2 top-1/2 -translate-y-1/2 text-[11px] text-zinc-600">{suffix}</span>{/if}
  </span>
</label>
