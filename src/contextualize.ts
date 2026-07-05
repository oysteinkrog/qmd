/**
 * contextualize.ts - Contextual retrieval for QMD (life-58z.6)
 *
 * Anthropic-style "contextual retrieval": before a chunk is embedded, generate
 * a short LLM blurb that situates it within its parent document, and prepend
 * that blurb to the text used for embedding (never to the text shown to the
 * user). This fixes the common failure mode where a chunk like "he mentioned
 * this again at the follow-up" carries no information about which document,
 * section, or entity it belongs to.
 *
 * This module is intentionally decoupled from src/store.ts (no DB import) to
 * avoid a circular dependency — store.ts's chunk_context table accessors are
 * passed in as a `ChunkContextCache` by the caller (see store.ts's
 * generateEmbeddings() wiring, life-58z.7). It's also decoupled from the
 * concrete `LlamaCpp` class — callers pass anything satisfying
 * `ContextualizerLLM`, which makes this trivially unit-testable with a fake.
 *
 * Reference: https://www.anthropic.com/engineering/contextual-retrieval
 */

/** Budget for the "whole document" context sent to the contextualizer LLM.
 *  Covers p95 (~5,230 words / ~6.9K tokens) of the vault's narrative notes
 *  verbatim; longer documents get head/tail truncated (see buildDocContext). */
export const DOC_CONTEXT_BUDGET_TOKENS = 8192;

/** Cache-key namespace for chunk_context rows. Bump this if the prompt or
 *  truncation strategy changes in a way that should invalidate old blurbs. */
export const CONTEXTUALIZER_MODEL_ID = "qmd-contextualizer-v1";

/** Conservative chars-per-token estimate, matching chunkDocumentByTokens's
 *  own heuristic (src/store.ts) — keeps buildDocContext a pure, synchronous
 *  function with no tokenizer dependency. */
const AVG_CHARS_PER_TOKEN = 3;

export interface ChunkContextResult {
  context: string;
  truncated: boolean;
}

/**
 * Anthropic's published contextual-retrieval prompt template, prefixed with
 * `/no_think` — qmd's generation model (a Qwen3 finetune, see
 * DEFAULT_GENERATE_MODEL in src/llm.ts) defaults to extended "thinking mode"
 * for anything outside its query-expansion training distribution, and a
 * 100-150 token budget is nowhere near enough to get through a thinking
 * preamble before the actual blurb — without this prefix, generate() reliably
 * returns empty text. Same fix expandQuery() already applies (src/llm.ts:1015).
 */
function buildContextualizePrompt(docContext: string, chunkText: string): string {
  return `/no_think <document>
${docContext}
</document>
Here is the chunk we want to situate within the whole document
<chunk>
${chunkText}
</chunk>
Please give a short succinct context to situate this chunk within the overall document for the purposes of improving search retrieval of the chunk. Answer only with the succinct context and nothing else.`;
}

/**
 * Build the bounded "whole document" context sent to the contextualizer LLM.
 *
 * - Documents within budget are returned verbatim.
 * - Documents over budget keep: frontmatter block + an h1-h3 heading outline
 *   + the first ~60% of the remaining budget from the head + the last ~40%
 *   from the tail. This preserves intro + conclusion + structure for
 *   long-tail narrative notes without a second LLM summarization pass.
 */
export function buildDocContext(
  body: string,
  budgetTokens: number = DOC_CONTEXT_BUDGET_TOKENS
): { text: string; truncated: boolean } {
  const budgetChars = budgetTokens * AVG_CHARS_PER_TOKEN;

  if (body.length <= budgetChars) {
    return { text: body, truncated: false };
  }

  // Frontmatter block (--- ... ---), if present
  const frontmatterMatch = body.match(/^---\n[\s\S]*?\n---\n/);
  const frontmatter = frontmatterMatch ? frontmatterMatch[0] : "";
  const rest = frontmatter ? body.slice(frontmatter.length) : body;

  // Heading outline: h1-h3 lines only, gives the contextualizer the doc's shape
  const headingLines = rest.split("\n").filter(line => /^#{1,3}\s/.test(line));
  const outline = headingLines.length > 0
    ? `\n[Document outline]\n${headingLines.join("\n")}\n`
    : "";

  const reserved = frontmatter.length + outline.length;
  const remaining = Math.max(budgetChars - reserved, 0);
  const headChars = Math.floor(remaining * 0.6);
  const tailChars = remaining - headChars;

  const head = rest.slice(0, headChars);
  const tail = tailChars > 0 ? rest.slice(-tailChars) : "";

  const text = `${frontmatter}${outline}\n${head}\n\n[... document truncated for contextualization ...]\n\n${tail}`;
  return { text, truncated: true };
}

/**
 * Minimal generation interface contextualizeChunk() needs. Satisfied by
 * LlamaCpp.generate() (src/llm.ts) — kept as a narrow interface so tests can
 * inject a lightweight fake instead of loading a real GGUF model.
 */
export interface ContextualizerLLM {
  generate(prompt: string, options?: { maxTokens?: number; temperature?: number }): Promise<{ text: string } | null>;
}

/**
 * One local LLM call to situate a chunk within its (possibly truncated) whole
 * document context. Returns the trimmed blurb text, or "" if generation
 * failed — callers should treat "" as "no context available", never throw
 * (a contextualization failure must not block embedding/indexing).
 */
export async function contextualizeChunk(
  llm: ContextualizerLLM,
  docContext: string,
  chunkText: string
): Promise<string> {
  const prompt = buildContextualizePrompt(docContext, chunkText);
  try {
    const result = await llm.generate(prompt, { maxTokens: 150, temperature: 0.3 });
    return (result?.text ?? "").trim();
  } catch {
    return "";
  }
}

/**
 * Cache backing for chunk_context rows, injected by the caller so this
 * module never touches SQLite directly (see file header). Implemented in
 * store.ts against the chunk_context table (life-58z.7).
 */
export interface ChunkContextCache {
  get(hash: string, seq: number, model: string): ChunkContextResult | null;
  set(hash: string, seq: number, model: string, context: string, truncated: boolean): void;
}

/**
 * Get a chunk's situating context, generating and caching it on a miss.
 * Content-hash-keyed: identical (hash, seq, model) never re-triggers the LLM.
 */
export async function getOrCreateChunkContext(
  cache: ChunkContextCache,
  llm: ContextualizerLLM,
  hash: string,
  seq: number,
  model: string,
  docContext: { text: string; truncated: boolean },
  chunkText: string
): Promise<ChunkContextResult> {
  const cached = cache.get(hash, seq, model);
  if (cached) return cached;

  const context = await contextualizeChunk(llm, docContext.text, chunkText);
  const result: ChunkContextResult = { context, truncated: docContext.truncated };
  cache.set(hash, seq, model, context, result.truncated);
  return result;
}
