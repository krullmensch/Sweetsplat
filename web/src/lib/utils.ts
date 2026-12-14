import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]): string {
  return twMerge(clsx(inputs));
}

export function fmt(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "–";
  return value.toFixed(digits);
}

export function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

/** Shared button recipes (matte-black studio palette, no gradients, no glow). */
export const ui = {
  primary:
    "inline-flex items-center justify-center gap-1.5 h-8 px-3 rounded-md bg-white text-black text-[13px] font-medium hover:bg-zinc-200 active:bg-zinc-300 disabled:opacity-40 disabled:pointer-events-none transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/40",
  secondary:
    "inline-flex items-center justify-center gap-1.5 h-8 px-3 rounded-md border border-white/10 bg-[#111114] text-zinc-200 text-[13px] hover:bg-white/[0.06] hover:text-white disabled:opacity-40 disabled:pointer-events-none transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/30",
  ghost:
    "inline-flex items-center justify-center gap-1.5 h-8 px-2.5 rounded-md text-zinc-400 text-[13px] hover:bg-white/[0.06] hover:text-white disabled:opacity-40 disabled:pointer-events-none transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/30",
  icon:
    "inline-flex items-center justify-center size-7 rounded-md text-zinc-400 hover:bg-white/[0.07] hover:text-white disabled:opacity-40 disabled:pointer-events-none transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/30",
  chip:
    "inline-flex items-center gap-1 h-7 px-2.5 rounded-md border border-white/10 bg-black/60 text-[12px] text-zinc-300 tabular-nums hover:bg-white/[0.08] hover:text-white transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/30",
  chipActive: "border-white/40 bg-white/[0.10] text-white",
  input:
    "h-7 w-full rounded-md border border-white/10 bg-black px-2 text-[12px] text-zinc-100 tabular-nums outline-none focus:border-white/30 transition-colors",
  label: "text-[11px] uppercase tracking-[0.06em] text-zinc-500",
};
