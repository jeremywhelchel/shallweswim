import { X } from "react-feather";
import { assertNever } from "../lib/assertNever";
import type {
  InstallOfferReadyState,
  InstallOfferState,
} from "../lib/installPrompt";

type InstallOfferBarProps = {
  onDismiss: () => void;
  onInstall: () => void;
  state: InstallOfferState;
};

function IosShareIcon() {
  return (
    <svg
      aria-hidden="true"
      className="mx-0.5 inline-block h-3.5 w-3.5 align-[-2px] text-swim-ink"
      fill="none"
      stroke="currentColor"
      strokeLinecap="round"
      strokeLinejoin="round"
      strokeWidth={2}
      viewBox="0 0 24 24"
    >
      <path d="M4 12v8a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-8" />
      <polyline points="16 6 12 2 8 6" />
      <line x1="12" x2="12" y1="2" y2="15" />
    </svg>
  );
}

function OfferContent({
  onInstall,
  state,
}: {
  onInstall: () => void;
  state: InstallOfferReadyState;
}) {
  switch (state.mode) {
    case "native":
      return (
        <>
          <div className="min-w-0 flex-1">
            <p className="font-semibold text-sm text-swim-ink leading-snug">
              Add to home screen
            </p>
            <p className="mt-0.5 text-slate-600 text-xs leading-snug">
              Check conditions in one tap.
            </p>
          </div>
          <button
            className="min-h-11 shrink-0 rounded-md bg-swim-blue px-3.5 py-2 font-semibold text-sm text-white transition-opacity hover:opacity-95 focus:outline-none focus:ring-2 focus:ring-swim-blue focus:ring-offset-2 disabled:opacity-60"
            disabled={state.isInstalling}
            onClick={onInstall}
            type="button"
          >
            Install
          </button>
        </>
      );
    case "ios-manual":
      return (
        <div className="min-w-0 flex-1">
          <p className="font-semibold text-sm text-swim-ink leading-snug">
            Add to home screen
          </p>
          <p className="mt-0.5 text-slate-600 text-xs leading-snug">
            Tap{" "}
            {state.shareViaMoreMenu ? (
              <>
                <strong className="font-semibold text-swim-ink">•••</strong>{" "}
                <span aria-hidden="true">→</span>
                <span className="sr-only">then</span>{" "}
              </>
            ) : null}
            <IosShareIcon />{" "}
            <strong className="font-semibold text-swim-ink">Share</strong>, then{" "}
            <strong className="font-semibold text-swim-ink">
              Add to Home Screen
            </strong>{" "}
            for one-tap checks.
          </p>
        </div>
      );
    default:
      return assertNever(state);
  }
}

export function InstallOfferBar({
  onDismiss,
  onInstall,
  state,
}: InstallOfferBarProps) {
  switch (state.kind) {
    case "ineligible":
    case "snoozed":
    case "dismissed":
    case "installed":
    case "waiting_for_prompt":
      return null;
    case "ready": {
      const isInstalling = state.mode === "native" && state.isInstalling;
      return (
        <aside
          aria-label="Add to home screen"
          className="fixed inset-x-0 bottom-0 z-30 border-swim-line border-t bg-white/95 pt-3 pr-[max(0.75rem,env(safe-area-inset-right))] pb-[max(0.75rem,env(safe-area-inset-bottom))] pl-[max(0.75rem,env(safe-area-inset-left))] shadow-[0_-6px_20px_rgba(23,32,51,0.1)] backdrop-blur"
        >
          <div className="mx-auto flex max-w-5xl items-center gap-2.5">
            <img
              alt=""
              aria-hidden="true"
              className="h-9 w-9 shrink-0 rounded-lg border border-slate-900/10 object-cover"
              height={36}
              src="/static/apple-touch-icon.png"
              width={36}
            />
            <OfferContent onInstall={onInstall} state={state} />
            <button
              aria-label="Dismiss install offer"
              className="-mr-2 inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-md text-slate-500 transition-colors hover:bg-slate-100 hover:text-swim-ink focus:outline-none focus:ring-2 focus:ring-swim-blue focus:ring-offset-2 disabled:opacity-40"
              disabled={isInstalling}
              onClick={onDismiss}
              type="button"
            >
              <X aria-hidden="true" size={18} />
            </button>
          </div>
        </aside>
      );
    }
    default:
      return assertNever(state);
  }
}
