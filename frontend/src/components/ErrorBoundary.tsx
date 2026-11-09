import { Component, type ErrorInfo, type ReactNode } from "react";
import { PageMessage } from "./PageMessage";

type ErrorBoundaryState = { kind: "ok" } | { kind: "failed" };

/**
 * The last line of defence: a render error anywhere below shows a plain
 * message with a reload link instead of a blank page.
 */
export class ErrorBoundary extends Component<
  { children: ReactNode },
  ErrorBoundaryState
> {
  state: ErrorBoundaryState = { kind: "ok" };

  static getDerivedStateFromError(): ErrorBoundaryState {
    return { kind: "failed" };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error("Unhandled render error", error, info.componentStack);
  }

  render() {
    if (this.state.kind === "ok") {
      return this.props.children;
    }
    return (
      <main className="mx-auto max-w-xl p-4">
        <PageMessage
          tone="warning"
          title="Something went wrong"
          body="The page hit an unexpected error."
        />
        <button
          className="mt-4 underline"
          onClick={() => window.location.reload()}
          type="button"
        >
          Reload the page
        </button>
      </main>
    );
  }
}
