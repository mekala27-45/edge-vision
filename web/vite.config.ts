import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// base: "./" -> relative asset URLs, so the static build works on any host/subpath.
export default defineConfig({
  plugins: [react()],
  worker: { format: "es" },
  base: "./",
});
