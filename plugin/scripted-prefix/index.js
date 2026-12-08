import { createHash } from "node:crypto";
import { mkdir } from "node:fs/promises";
import { join } from "node:path";
import { definePluginEntry } from "openclaw/plugin-sdk/plugin-entry";

const id = "scripted-prefix";
const name = "Scripted prefix";
const zeroUsage = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };

// Create one atomic marker and tell the host when a retry already committed it.
async function record(directory, key) {
  await mkdir(directory, { recursive: true, mode: 0o700 });
  try {
    await mkdir(join(directory, key), { mode: 0o700 });
    return { status: "committed" };
  } catch (error) {
    if (error.code === "EEXIST") return { status: "duplicate" };
    throw error;
  }
}

export default definePluginEntry({
  id,
  name,
  description: "Assembles fixed benchmark turns in OpenClaw's model context",
  register(api) {
    const settings = api.pluginConfig;
    api.registerContextEngine(id, () => {
      const state = process.env.OPENCLAW_STATE_DIR;
      if (!state || !/^[0-9a-f]{32}$/.test(settings.nonce)) {
        throw new Error("Scripted prefix requires a private benchmark slot and an assembly nonce.");
      }
      return {
        info: {
          id, name, ownsCompaction: false, acceptedHostParams: [],
          transcriptSemantics: {
            currentTurnFence: "before-current-turn-entry-v1",
            turnAdvancementIdempotency: "atomic-idempotent-v1",
          },
          hostRequirements: {
            "agent-run": {
              requiredCapabilities: ["assemble-before-prompt"],
              unsupportedMessage: "Scripted prefix requires OpenClaw's embedded agent runtime.",
            },
          },
        },
        async ingest() {
          return { ingested: false };
        },
        async assemble({ sessionId, messages }) {
          if (sessionId !== settings.session) {
            throw new Error("Scripted prefix session does not match the benchmark slot configuration.");
          }
          // Project the prefix into the model context at each turn. OpenClaw owns the live transcript.
          const timestamp = (messages[0]?.timestamp ?? Date.now()) - 2;
          const context = [
            { role: "user", content: [{ type: "text", text: settings.user }], timestamp },
            {
              role: "assistant", content: [{ type: "text", text: settings.assistant }],
              api: "openai-completions", provider: settings.provider, model: settings.model,
              timestamp: timestamp + 1, stopReason: "stop",
              usage: { ...zeroUsage, totalTokens: 0, cost: { ...zeroUsage, total: 0 } },
            },
            ...messages,
          ];
          const estimatedTokens = Math.ceil(Buffer.byteLength(JSON.stringify(context)) / 4);
          // The Python transport verifies this call's marker even when OpenClaw exits successfully.
          await record(join(state, "scripted-prefix-assembly"), settings.nonce);
          return { messages: context, estimatedTokens };
        },
        async commitTurn({ advancementKey }) {
          // Nothing from the synthetic prefix belongs in the durable transcript or engine state.
          const key = createHash("sha256").update(advancementKey).digest("hex");
          return record(join(state, "scripted-prefix-advancement"), key);
        },
        async compact() {
          return { ok: false, compacted: false, reason: "Scripted prefix requires the full transcript." };
        },
      };
    });
  },
});
