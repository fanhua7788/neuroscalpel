import { useEffect, useRef } from "react";

import type { ForwardOptions, ForwardResult, ModelMetaLike, NeuroScalpelEngine } from "../engine";
import type { SceneCase } from "../lib/scene";
import type { TokenAppearance } from "../lib/tokens";
import { Guide } from "./Guide";

interface HelpModalProps {
  open: boolean;
  engine: NeuroScalpelEngine;
  meta: ModelMetaLike;
  mainCase: SceneCase;
  controlCase: SceneCase;
  appearance: TokenAppearance;
  runForward: (tokens: readonly number[], options?: ForwardOptions) => ForwardResult;
  beginAction: () => void;
  finishAction: () => void;
  onClose: () => void;
}

export function HelpModal({
  open,
  engine,
  meta,
  mainCase,
  controlCase,
  appearance,
  runForward,
  beginAction,
  finishAction,
  onClose,
}: HelpModalProps) {
  const closeRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    if (!open) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    closeRef.current?.focus();
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  return (
    <div
      className="modal-backdrop help-backdrop"
      role="presentation"
      hidden={!open}
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div className="modal-panel help-panel" role="dialog" aria-modal="true" aria-labelledby="help-title">
        <div className="modal-head">
          <div>
            <div className="modal-kicker">HELP · 五步带练（收纳原 Session 3 引导）</div>
            <h2 id="help-title">帮助 / 五步带练 · 标本 I 记忆脑</h2>
          </div>
          <button
            type="button"
            ref={closeRef}
            className="modal-close"
            onClick={onClose}
            aria-label="关闭帮助"
          >
            ×
          </button>
        </div>
        <div className="modal-body help-body">
          <Guide
            engine={engine}
            meta={meta}
            mainCase={mainCase}
            controlCase={controlCase}
            appearance={appearance}
            runForward={runForward}
            beginAction={beginAction}
            finishAction={finishAction}
          />
        </div>
      </div>
    </div>
  );
}
