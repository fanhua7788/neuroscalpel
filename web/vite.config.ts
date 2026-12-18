import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  build: {
    // The single-page app ships the pure-TS inference engine + UI in one
    // minified chunk (~535 kB, ~160 kB gzip); keep the build output warning-free.
    chunkSizeWarningLimit: 650,
  },
});
