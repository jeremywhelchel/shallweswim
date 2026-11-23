import { useCallback, useEffect, useSyncExternalStore } from "react";
import {
  dismissInstallOffer,
  evaluateInstallOffer,
  getInstallPromptStoreVersion,
  getNativePromptAvailability,
  getUnsavedInstallFallback,
  type InstallOfferState,
  readBrowserEnvironment,
  recordInstallOfferSeenOnce,
  subscribeInstallPromptStore,
  triggerNativeInstallPrompt,
} from "../lib/installPrompt";
import { readAppPreferences } from "../lib/preferences";

export type InstallOfferController = {
  onDismiss: () => void;
  onInstall: () => void;
  state: InstallOfferState;
};

export function useInstallOffer(): InstallOfferController {
  // Re-render whenever beforeinstallprompt, appinstalled, dismiss, install,
  // or decision-affecting cross-tab storage updates change install-offer state.
  useSyncExternalStore(
    subscribeInstallPromptStore,
    getInstallPromptStoreVersion,
    getInstallPromptStoreVersion,
  );

  const state = evaluateInstallOffer(
    readAppPreferences().installPrompt,
    readBrowserEnvironment(),
    getNativePromptAvailability(),
    Date.now(),
    getUnsavedInstallFallback(),
  );

  useEffect(() => {
    if (state.kind === "ready") {
      recordInstallOfferSeenOnce();
    }
  }, [state.kind]);

  const onDismiss = useCallback(() => {
    dismissInstallOffer();
  }, []);

  const onInstall = useCallback(() => {
    void triggerNativeInstallPrompt();
  }, []);

  return { onDismiss, onInstall, state };
}
