import { Outlet } from "react-router-dom";
import { useInstallOffer } from "../hooks/useInstallOffer";
import { InstallOfferBar } from "./InstallOfferBar";

export function AppShell() {
  const offer = useInstallOffer();
  const hasInstallOffer = offer.state.kind === "ready";

  return (
    <div className="min-h-dvh bg-swim-mist text-swim-ink">
      <main
        className={[
          "mx-auto max-w-5xl px-3 pt-3 sm:px-4 sm:pt-6",
          hasInstallOffer
            ? "pb-[calc(7rem+env(safe-area-inset-bottom))]"
            : "pb-3 sm:pb-6",
        ].join(" ")}
      >
        <Outlet />
      </main>
      <InstallOfferBar
        onDismiss={offer.onDismiss}
        onInstall={offer.onInstall}
        state={offer.state}
      />
    </div>
  );
}
