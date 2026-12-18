import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    environment: "node",
    include: ["tests/**/*.test.ts"],
    testTimeout: 180000,
    hookTimeout: 180000,
    // Run parity and bench sequentially: avoids meta backfill race and keeps
    // benchmark timings free from concurrent test-worker CPU contention.
    fileParallelism: false,
  },
});
