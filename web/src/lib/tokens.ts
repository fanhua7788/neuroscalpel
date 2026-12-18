/**
 * Token display helpers.
 *
 * Underlying token IDs (0..31) never change. The UI can swap between:
 *   - "pattern": high-recognition colorful emoji + short Chinese name (default)
 *   - "number":  "#0" .. "#31"
 */

export type TokenAppearance = "pattern" | "number";

export interface TokenMeta {
  emoji: string;
  name: string;
}

export const VOCAB_SIZE = 32;

export const TOKEN_META: readonly TokenMeta[] = [
  { emoji: "☀️", name: "太阳" }, // 0
  { emoji: "🌙", name: "月亮" }, // 1
  { emoji: "⭐", name: "星星" }, // 2
  { emoji: "☁️", name: "白云" }, // 3
  { emoji: "🔔", name: "铃铛" }, // 4  ← dev_086_2 target / repeated answer pattern
  { emoji: "🎁", name: "礼物" }, // 5  ← control target
  { emoji: "🎈", name: "气球" }, // 6
  { emoji: "🎸", name: "吉他" }, // 7
  { emoji: "⚽", name: "足球" }, // 8
  { emoji: "🏀", name: "篮球" }, // 9
  { emoji: "🚗", name: "汽车" }, // 10
  { emoji: "🚀", name: "火箭" }, // 11
  { emoji: "🍎", name: "苹果" }, // 12 ← tampered token
  { emoji: "🍌", name: "香蕉" }, // 13
  { emoji: "🍉", name: "西瓜" }, // 14
  { emoji: "🍓", name: "草莓" }, // 15
  { emoji: "🌸", name: "花朵" }, // 16
  { emoji: "🌳", name: "大树" }, // 17
  { emoji: "🍄", name: "蘑菇" }, // 18
  { emoji: "🦋", name: "蝴蝶" }, // 19
  { emoji: "🐶", name: "小狗" }, // 20
  { emoji: "🐟", name: "小鱼" }, // 21
  { emoji: "🐱", name: "小猫" }, // 22 ← dev_086_2 repeated pattern
  { emoji: "🐼", name: "熊猫" }, // 23
  { emoji: "🐧", name: "企鹅" }, // 24
  { emoji: "🦊", name: "狐狸" }, // 25
  { emoji: "🔑", name: "钥匙" }, // 26 ← dev_086_2 repeated pattern
  { emoji: "🔥", name: "火焰" }, // 27
  { emoji: "⛰️", name: "高山" }, // 28
  { emoji: "🌊", name: "海浪" }, // 29
  { emoji: "🌈", name: "彩虹" }, // 30
  { emoji: "❄️", name: "雪花" }, // 31
];

export function tokenMeta(token: number): TokenMeta {
  return TOKEN_META[((token % VOCAB_SIZE) + VOCAB_SIZE) % VOCAB_SIZE];
}

/** Unified token name used by strips, highlights, Top-5 and every narrative line. */
export function formatToken(token: number, appearance: TokenAppearance): string {
  if (appearance === "number") return `#${token}`;
  const meta = tokenMeta(token);
  return `${meta.emoji}${meta.name}`;
}

export function formatTokenList(tokens: readonly number[], appearance: TokenAppearance): string {
  return tokens.map((t) => formatToken(t, appearance)).join("、");
}
