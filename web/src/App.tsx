import { MotionConfig } from "motion/react";
import { AppShell } from "./shell/AppShell";
import { AppStateProvider } from "./state/AppState";
import { ResearchFormProvider } from "./state/ResearchForm";

export function App() {
  return (
    // reducedMotion="user": motion components honour prefers-reduced-motion as a second guard;
    // our own components already render static states when it is set.
    <MotionConfig reducedMotion="user">
      <AppStateProvider>
        <ResearchFormProvider>
          <AppShell />
        </ResearchFormProvider>
      </AppStateProvider>
    </MotionConfig>
  );
}
