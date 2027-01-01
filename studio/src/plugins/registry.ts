import { chotuTtsPlugin } from "./chotu-tts";
import { tinyAsrPlugin } from "./tinyasr";
import type { ZooModelPlugin } from "./types";

/**
 * Single source of truth for every model plugin in Tensa-Zoo Studio.
 * Adding a new edge model is a one-line import + append here.
 */
export const ZOO_PLUGINS: readonly ZooModelPlugin[] = [chotuTtsPlugin, tinyAsrPlugin];

export function findPlugin(id: string): ZooModelPlugin | undefined {
  return ZOO_PLUGINS.find((p) => p.id === id);
}
