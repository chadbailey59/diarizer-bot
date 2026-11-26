import { defineConfig } from "vite";

// The bot runs on port 7880; proxy its WebRTC signalling endpoint.
export default defineConfig({
  server: {
    host: "127.0.0.1",
    port: 5180,
    // Reached over Tailscale through `tailscale serve` (HTTPS is needed for the mic).
    allowedHosts: [".ts.net"],
    proxy: { "/api": "http://localhost:7880", "/start": "http://localhost:7880" },
  },
});
