// Minimal Node globals used by vite.config.ts. The web project deliberately has no @types/node
// dependency; if it is ever added, delete this file.
declare const process: { env: Record<string, string | undefined> };
