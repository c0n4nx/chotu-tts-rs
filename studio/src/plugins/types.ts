import type { LucideIcon } from "lucide-react";
import type { ComponentType } from "react";
import type { LocalizedText } from "../i18n";

export type ModelCategory = "tts" | "asr" | "vad" | "audio" | "vision" | "nlp";

export interface PluginMetric {
  readonly label: LocalizedText;
  readonly value: string;
  readonly accent?: "accent" | "emerald" | "metal";
}

export interface PluginWorkspaceProps {
  /** Navigate to another Studio plugin or route. */
  readonly onNavigate: (route: string) => void;
}

/**
 * Pluggable model contract for Tensa-Zoo Studio.
 * Registering one object in `src/plugins/registry.ts` automatically wires the model into:
 * - Bilingual GitHub Pages Landing Showcase
 * - Studio Sidebar Navigation
 * - Studio Model Catalog
 * - Runtime & WASM Inspector
 */
export interface ZooModelPlugin {
  readonly id: string;
  readonly category: ModelCategory;
  readonly icon: LucideIcon;
  readonly name: LocalizedText;
  readonly shortName: LocalizedText;
  readonly tagline: LocalizedText;
  readonly description: LocalizedText;
  readonly badges: readonly string[];
  readonly metrics: readonly PluginMetric[];
  readonly architecture: LocalizedText;
  readonly coreCrate: string;
  readonly trainCrate: string;
  readonly npmPackage: string;
  readonly wasmArtifacts: readonly { label: string; path: string; sizeHint: string }[];
  readonly trainCommand: string;
  readonly Component: ComponentType<PluginWorkspaceProps>;
}
