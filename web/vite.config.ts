import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Three-page build, matching the routes api.py serves:
//   index.html        → GET /
//   characters.html   → GET /characters
//   add-show.html     → GET /add-show
// Paths are relative to this config's directory (Vite's project root). Output
// lands in ../static/dist; api.py serves those files and mounts /assets from
// there. base:"/" keeps absolute asset URLs (all pages live at the web root).
export default defineConfig({
  plugins: [react()],
  base: "/",
  build: {
    outDir: "../static/dist",
    emptyOutDir: true,
    rollupOptions: {
      input: {
        index: "index.html",
        characters: "characters.html",
        addshow: "add-show.html",
      },
    },
  },
});
