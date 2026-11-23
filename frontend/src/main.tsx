import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { ErrorBoundary } from "./components/ErrorBoundary";
import {
  initInstallPromptCapture,
  recordOrganicVisitIfEligible,
} from "./lib/installPrompt";
import { App } from "./routes/App";
import "./styles/app.css";

initInstallPromptCapture();
recordOrganicVisitIfEligible();

const root = document.getElementById("root");

if (!root) {
  throw new Error("Root element #root was not found");
}

createRoot(root).render(
  <StrictMode>
    <ErrorBoundary>
      <App />
    </ErrorBoundary>
  </StrictMode>,
);
