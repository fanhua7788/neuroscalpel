import type { TokenAppearance } from "../lib/tokens";
import { tokenMeta } from "../lib/tokens";

export type TokenFaceSize = "xs" | "sm" | "md" | "lg";

/**
 * Unified token face for the currently selected appearance:
 *   - pattern: colorful emoji + short Chinese name
 *   - number:  #0 .. #31
 */
export function TokenFace({
  token,
  appearance,
  size = "md",
}: {
  token: number;
  appearance: TokenAppearance;
  size?: TokenFaceSize;
}) {
  if (appearance === "number") {
    return <span className={`token-face token-face-num size-${size}`}>#{token}</span>;
  }
  const meta = tokenMeta(token);
  return (
    <span className={`token-face token-face-pattern size-${size}`}>
      <span className="token-emoji" aria-hidden="true">
        {meta.emoji}
      </span>
      <span className="token-name">{meta.name}</span>
    </span>
  );
}
