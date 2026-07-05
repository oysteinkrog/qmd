/**
 * contextualize.test.ts - Unit tests for contextual retrieval (life-58z.6)
 *
 * buildDocContext/contextualizeChunk/getOrCreateChunkContext are pure/injectable,
 * so these tests use a fake LLM + in-memory cache and never load a real GGUF model.
 */

import { describe, test, expect, vi } from "vitest";
import {
  DOC_CONTEXT_BUDGET_TOKENS,
  CONTEXTUALIZER_MODEL_ID,
  buildDocContext,
  contextualizeChunk,
  getOrCreateChunkContext,
  type ContextualizerLLM,
  type ChunkContextCache,
  type ChunkContextResult,
} from "../src/contextualize.js";

// =============================================================================
// Test doubles
// =============================================================================

function makeFakeLlm(response: string = "This chunk discusses X within the Y section."): ContextualizerLLM & { calls: string[] } {
  const calls: string[] = [];
  return {
    calls,
    generate: vi.fn(async (prompt: string) => {
      calls.push(prompt);
      return { text: response };
    }),
  };
}

function makeInMemoryCache(): ChunkContextCache & { store: Map<string, ChunkContextResult> } {
  const store = new Map<string, ChunkContextResult>();
  const key = (hash: string, seq: number, model: string) => `${hash}:${seq}:${model}`;
  return {
    store,
    get: (hash, seq, model) => store.get(key(hash, seq, model)) ?? null,
    set: (hash, seq, model, context, truncated) => {
      store.set(key(hash, seq, model), { context, truncated });
    },
  };
}

// =============================================================================
// buildDocContext
// =============================================================================

describe("buildDocContext", () => {
  test("returns the document as-is when within budget", () => {
    const body = "# Short Doc\n\nJust a few sentences of narrative content.";
    const result = buildDocContext(body, DOC_CONTEXT_BUDGET_TOKENS);

    expect(result.truncated).toBe(false);
    expect(result.text).toBe(body);
  });

  test("truncates documents over budget, keeping frontmatter + heading outline + head/tail", () => {
    // Build a >8K-token synthetic doc (well over budgetTokens * 3 chars/token).
    const frontmatter = "---\ntitle: Long Narrative Note\ndomain: health\n---\n";
    const heading1 = "# Long Narrative Note\n";
    const heading2 = "## Background\n";
    const filler = "This is a filler sentence describing routine events. ".repeat(2000); // ~110K chars
    const heading3 = "## Conclusion\n";
    const tailMarker = "FINAL_TAIL_MARKER_UNIQUE_STRING";
    const headMarker = "OPENING_HEAD_MARKER_UNIQUE_STRING";

    const body = `${frontmatter}${heading1}${headMarker}\n${heading2}${filler}${heading3}${tailMarker}\n`;

    const result = buildDocContext(body, 100); // tiny budget to force truncation deterministically

    expect(result.truncated).toBe(true);
    expect(result.text).toContain("title: Long Narrative Note"); // frontmatter preserved
    expect(result.text).toContain("[Document outline]");
    expect(result.text).toContain("# Long Narrative Note"); // h1 in outline
    expect(result.text).toContain("## Background"); // h2 in outline
    expect(result.text).toContain("## Conclusion"); // h3 in outline
    expect(result.text).toContain(headMarker); // head slice included
    expect(result.text).toContain(tailMarker); // tail slice included
    expect(result.text).not.toContain(filler.slice(1000, 2000)); // middle filler dropped
  });

  test("handles documents with no frontmatter or headings", () => {
    const body = "Plain prose with no structure at all. ".repeat(500);
    const result = buildDocContext(body, 50);

    expect(result.truncated).toBe(true);
    expect(result.text.length).toBeGreaterThan(0);
  });
});

// =============================================================================
// contextualizeChunk
// =============================================================================

describe("contextualizeChunk", () => {
  test("calls the LLM with a prompt containing the document and chunk, returns trimmed text", async () => {
    const llm = makeFakeLlm("  Situates this chunk in the referral section.  ");
    const result = await contextualizeChunk(llm, "<doc context>", "the referral");

    expect(result).toBe("Situates this chunk in the referral section.");
    expect(llm.calls).toHaveLength(1);
    expect(llm.calls[0]).toContain("<doc context>");
    expect(llm.calls[0]).toContain("the referral");
    expect(llm.calls[0]).toContain("succinct context");
  });

  test("returns empty string (never throws) when the LLM call fails", async () => {
    const llm: ContextualizerLLM = { generate: vi.fn(async () => { throw new Error("model unavailable"); }) };
    const result = await contextualizeChunk(llm, "<doc>", "<chunk>");
    expect(result).toBe("");
  });

  test("returns empty string when the LLM returns null", async () => {
    const llm: ContextualizerLLM = { generate: vi.fn(async () => null) };
    const result = await contextualizeChunk(llm, "<doc>", "<chunk>");
    expect(result).toBe("");
  });
});

// =============================================================================
// getOrCreateChunkContext — cache behavior
// =============================================================================

describe("getOrCreateChunkContext", () => {
  test("generates and caches on first call, hits cache on second call for the same (hash, seq, model)", async () => {
    const llm = makeFakeLlm("Blurb for chunk 0.");
    const cache = makeInMemoryCache();
    const docContext = buildDocContext("# Doc\n\nSome content.");

    const first = await getOrCreateChunkContext(cache, llm, "hash-abc", 0, CONTEXTUALIZER_MODEL_ID, docContext, "Some content.");
    expect(first.context).toBe("Blurb for chunk 0.");
    expect(llm.calls).toHaveLength(1);

    const second = await getOrCreateChunkContext(cache, llm, "hash-abc", 0, CONTEXTUALIZER_MODEL_ID, docContext, "Some content.");
    expect(second.context).toBe("Blurb for chunk 0.");
    // Cache hit: the LLM must not be called again
    expect(llm.calls).toHaveLength(1);
  });

  test("treats different seq for the same hash as separate cache entries", async () => {
    const llm = makeFakeLlm();
    const cache = makeInMemoryCache();
    const docContext = buildDocContext("# Doc\n\nMulti-chunk content.");

    await getOrCreateChunkContext(cache, llm, "hash-xyz", 0, CONTEXTUALIZER_MODEL_ID, docContext, "chunk 0 text");
    await getOrCreateChunkContext(cache, llm, "hash-xyz", 1, CONTEXTUALIZER_MODEL_ID, docContext, "chunk 1 text");

    expect(llm.calls).toHaveLength(2);
    expect(cache.store.size).toBe(2);
  });

  test("treats different model namespace as separate cache entries (prompt/model version bump)", async () => {
    const llm = makeFakeLlm();
    const cache = makeInMemoryCache();
    const docContext = buildDocContext("# Doc\n\nContent.");

    await getOrCreateChunkContext(cache, llm, "hash-v", 0, "qmd-contextualizer-v1", docContext, "chunk text");
    await getOrCreateChunkContext(cache, llm, "hash-v", 0, "qmd-contextualizer-v2", docContext, "chunk text");

    expect(llm.calls).toHaveLength(2); // v2 is a cache miss even though hash+seq match
  });

  test("propagates the truncated flag from docContext into the cached result", async () => {
    const llm = makeFakeLlm();
    const cache = makeInMemoryCache();
    const truncatedDocContext = { text: "[... truncated ...]", truncated: true };

    const result = await getOrCreateChunkContext(cache, llm, "hash-t", 0, CONTEXTUALIZER_MODEL_ID, truncatedDocContext, "chunk");
    expect(result.truncated).toBe(true);

    const cached = cache.get("hash-t", 0, CONTEXTUALIZER_MODEL_ID);
    expect(cached?.truncated).toBe(true);
  });
});
