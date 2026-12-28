export type VoiceId =
  | "zf_wenjing"
  | "zm_zheyuan"
  | "af_heart"
  | "am_adam"
  | "af_bella"
  | "af_nicole"
  | "am_fenrir"
  | "am_michael"
  | "bf_emma"
  | "bm_lewis";

export interface VoiceInfo {
  readonly id: VoiceId;
  readonly name: string;
  readonly lang: "zh-en" | "en-us" | "en-gb";
  readonly gender: "female" | "male";
  readonly description: string;
}

export const VOICES: readonly VoiceInfo[] = [
  { id: "zf_wenjing", name: "Wenjing (文静)", lang: "zh-en", gender: "female", description: "Warm clear Mandarin & bilingual code-switching" },
  { id: "zm_zheyuan", name: "Zheyuan (哲远)", lang: "zh-en", gender: "male", description: "Steady broadcast Mandarin & technical bilingual" },
  { id: "af_heart", name: "Heart", lang: "en-us", gender: "female", description: "Warm natural American English" },
  { id: "am_adam", name: "Adam", lang: "en-us", gender: "male", description: "Deep studio American English" },
  { id: "af_bella", name: "Bella", lang: "en-us", gender: "female", description: "Crisp expressive American English" },
  { id: "af_nicole", name: "Nicole", lang: "en-us", gender: "female", description: "Soft intimate American English" },
  { id: "am_fenrir", name: "Fenrir", lang: "en-us", gender: "male", description: "Rich resonant American English" },
  { id: "am_michael", name: "Michael", lang: "en-us", gender: "male", description: "Clear broadcast American English" },
  { id: "bf_emma", name: "Emma", lang: "en-gb", gender: "female", description: "Natural British English" },
  { id: "bm_lewis", name: "Lewis", lang: "en-gb", gender: "male", description: "Classic British English" },
] as const;
