
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

function externalizeOnnxWasmUrls() {
  return {
    name: "externalize-onnx-wasm-urls",
    enforce: "pre" as const,

    transform(code: string, id: string) {
      if (!id.includes("onnxruntime-web")) {
        return null;
      }

      if (!code.includes(".wasm")) {
        return null;
      }

      return {
        code: `const URL2 = URL;\n${code.replace(
          /\bnew\s+URL\s*\(/g,
          "new URL2("
        )}`,
        map: null,
      };
    },
  };
}

export default defineConfig({
  plugins: [
    react(),
    externalizeOnnxWasmUrls(),
  ],

  server: {
    proxy: {
      "/calibration-api": {
        target: "http://127.0.0.1:8765",
        changeOrigin: true,
        rewrite: (path) =>
          path.replace(/^\/calibration-api/, ""),
      },
    },
  },
});
