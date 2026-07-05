/**
 * Contextual Retrieval Eval (life-58z.9)
 *
 * Measures whether contextual retrieval (life-58z.7 embed-side blurb +
 * life-58z.8 rerank-side blurb) actually improves recall on the specific
 * failure mode it's meant to fix: a query whose only matching text lives in
 * a chunk that, on its own, carries none of the identifying context (title,
 * subject, entity) from the rest of its document — because that context
 * landed in a different chunk.
 *
 * This is a self-contained companion to test/eval.test.ts's baseline BM25/
 * vector/hybrid suite (which uses eval-docs/, a different, easier fixture
 * set with no cross-chunk decontextualization problem to solve). It builds
 * its own temp SQLite index directly via src/store.ts (no live index, no
 * `qmd embed`/`qmd collection add` — see qmd's own CLAUDE.md on never running
 * those automatically) and runs TWO full `hybridQuery()` passes over the
 * SAME 5 fixture docs (test/eval-docs-contextual/, each long enough to span
 * 2-3 chunks so a doc's title and its vague "the referral"/"the vendor"/etc.
 * payload sentence land in different chunks — see life-58z.9 commit for the
 * char-offset verification):
 *
 *   - baseline:   contextualize=false, QMD_RERANK_USE_CONTEXT unset (today's
 *                 default behavior — bare chunk text at both embed and
 *                 rerank stages)
 *   - contextual: contextualize=true (life-58z.7 blurb prepended before
 *                 embedding), QMD_RERANK_USE_CONTEXT=1 (life-58z.8 blurb
 *                 prepended to rerank input)
 *
 * Run directly:  npx vitest run test/eval-contextual.test.ts
 * (skipped automatically in CI, like the rest of the real-LLM integration
 * suite — it loads real GGUF models and does real inference, ~2-4 min total)
 */

import { describe, test, expect, beforeAll, afterAll } from "vitest";
import { readFileSync, readdirSync } from "fs";
import { join, basename } from "path";
import { createHash } from "crypto";
import { fileURLToPath } from "url";
import { dirname } from "path";
import { mkdtempSync, rmSync } from "fs";
import { tmpdir } from "os";

const tempDir = mkdtempSync(join(tmpdir(), "qmd-eval-ctx-"));

// Two fully separate on-disk indexes so the baseline and contextual runs
// can't leak embeddings/chunk_context into each other.
const BASELINE_DB = join(tempDir, "baseline.sqlite");
const CONTEXTUAL_DB = join(tempDir, "contextual.sqlite");

import {
  createStore,
  insertContent,
  insertDocument,
  upsertStoreCollection,
  generateEmbeddings,
  hybridQuery,
  type Store,
} from "../src/store.js";
import { disposeDefaultLlamaCpp } from "../src/llm.js";

const COLLECTION = "eval-ctx";

// One hand-labeled query per fixture doc, deliberately paraphrased to avoid
// literal keyword overlap with the doc (no "referral"/"specialist"/"vendor"/
// "migration"/"biometrics"/"preschool" — the words the doc and an easy query
// would both use). This matters because qmd's hybrid search always includes
// whole-document BM25 in its RRF fusion (unaffected by chunk-level
// decontextualization — see the design doc's non-goals section), so a query
// sharing any keyword with the document title/body lets BM25 find the right
// doc regardless of whether the vector/rerank stage sees a contextualized
// chunk. An easy first attempt at this fixture set (literal keyword queries)
// scored 100% Hit@1 on BOTH baseline and contextual — a ceiling effect that
// proved nothing. Paraphrasing away from the doc's own vocabulary forces the
// query through embedding-similarity and reranking on the *chunk itself*,
// which is the actual mechanism contextual retrieval changes.
const evalQueries: { query: string; expectedDoc: string }[] = [
  { query: "still haven't heard back after they sent the paperwork to the heart doctor", expectedDoc: "pediatric-cardiology-followup" },
  { query: "the price for redoing the kitchen came in higher than we expected", expectedDoc: "kitchen-renovation-contractor" },
  { query: "the big system switch went fine over the weekend, nothing broke", expectedDoc: "database-migration-rollout" },
  { query: "still waiting to hear when they'll take our fingerprints for the paperwork", expectedDoc: "visa-renewal-process" },
  { query: "she got a spot at the school we wanted and starts after summer", expectedDoc: "preschool-enrollment" },
];

function loadFixtureDocs(): { file: string; title: string; hash: string; body: string }[] {
  const dir = join(dirname(fileURLToPath(import.meta.url)), "eval-docs-contextual");
  return readdirSync(dir)
    .filter(f => f.endsWith(".md"))
    .map(file => {
      const body = readFileSync(join(dir, file), "utf-8");
      const title = body.split("\n")[0]?.replace(/^#\s*/, "") || file;
      const hash = createHash("sha256").update(body).digest("hex").slice(0, 12);
      return { file, title, hash, body };
    });
}

function seedDocs(store: Store, docs: ReturnType<typeof loadFixtureDocs>) {
  const now = new Date().toISOString();
  for (const doc of docs) {
    insertContent(store.db, doc.hash, doc.body, now);
    insertDocument(store.db, COLLECTION, doc.file, doc.title, doc.hash, now, now);
  }
}

interface QueryRank {
  query: string;
  rank: number; // 1-based position of the expected doc, or -1 if not in the returned set
}

/** Run every query once (limit=5) and record the expected doc's rank, so
 *  Hit@1/Hit@3/Hit@5 can all be derived from a single hybridQuery() pass
 *  instead of re-running the (expensive, real-inference) pipeline per topK. */
async function rankQueries(
  store: Store,
  queries: typeof evalQueries,
  extraEnv?: Record<string, string>
): Promise<QueryRank[]> {
  const prevEnv: Record<string, string | undefined> = {};
  if (extraEnv) {
    for (const [k, v] of Object.entries(extraEnv)) {
      prevEnv[k] = process.env[k];
      process.env[k] = v;
    }
  }

  try {
    const ranks: QueryRank[] = [];
    for (const { query, expectedDoc } of queries) {
      const results = await hybridQuery(store, query, { collection: COLLECTION, limit: 5 });
      const idx = results.findIndex(r => basename(r.file).includes(expectedDoc));
      ranks.push({ query, rank: idx === -1 ? -1 : idx + 1 });
    }
    return ranks;
  } finally {
    if (extraEnv) {
      for (const [k, v] of Object.entries(prevEnv)) {
        if (v === undefined) delete process.env[k];
        else process.env[k] = v;
      }
    }
  }
}

function hitRateAtK(ranks: QueryRank[], k: number): number {
  const hits = ranks.filter(r => r.rank >= 1 && r.rank <= k).length;
  return hits / ranks.length;
}

// Real GGUF inference throughout (embed + expandQuery + rerank, doubled for
// two full passes) — skipped in CI like the rest of the LLM integration suite.
describe.skipIf(!!process.env.CI)("Contextual retrieval eval (life-58z.9)", () => {
  let baselineStore: Store;
  let contextualStore: Store;
  let baselineRanks: QueryRank[];
  let contextualRanks: QueryRank[];

  beforeAll(async () => {
    const docs = loadFixtureDocs();

    // --- Baseline: contextualize left at its default (off) ---
    process.env.INDEX_PATH = BASELINE_DB;
    baselineStore = createStore(BASELINE_DB);
    seedDocs(baselineStore, docs);
    upsertStoreCollection(baselineStore.db, COLLECTION, { path: "/dev/null", pattern: "**/*.md" });
    await generateEmbeddings(baselineStore, { collection: COLLECTION });
    baselineRanks = await rankQueries(baselineStore, evalQueries);

    // --- Contextual: embed-side blurb (life-58z.7) + rerank-side blurb (life-58z.8) ---
    process.env.INDEX_PATH = CONTEXTUAL_DB;
    contextualStore = createStore(CONTEXTUAL_DB);
    seedDocs(contextualStore, docs);
    upsertStoreCollection(contextualStore.db, COLLECTION, { path: "/dev/null", pattern: "**/*.md", contextualize: true });
    await generateEmbeddings(contextualStore, { collection: COLLECTION });
    contextualRanks = await rankQueries(contextualStore, evalQueries, { QMD_RERANK_USE_CONTEXT: "1" });

    const fmt = (ranks: QueryRank[]) =>
      [1, 3, 5].map(k => `Hit@${k}=${(hitRateAtK(ranks, k) * 100).toFixed(0)}%`).join(" ");

    // eslint-disable-next-line no-console
    console.log("\n=== Contextual retrieval eval (life-58z.9) ===");
    console.log(`baseline   (contextualize=false):  ${fmt(baselineRanks)}`);
    console.log(`  ranks: ${baselineRanks.map(r => `${r.query} -> #${r.rank}`).join(" | ")}`);
    console.log(`contextual (life-58z.7 + .8 on):    ${fmt(contextualRanks)}`);
    console.log(`  ranks: ${contextualRanks.map(r => `${r.query} -> #${r.rank}`).join(" | ")}`);
  }, 10 * 60 * 1000); // real embed + rerank + query-expansion, twice, on CPU-only test hardware

  afterAll(async () => {
    baselineStore?.close();
    contextualStore?.close();
    await disposeDefaultLlamaCpp();
    rmSync(tempDir, { recursive: true, force: true });
  });

  test("records the baseline and contextual ranks for comparison", () => {
    // No fixed pass/fail bar here — 5 queries is too small an n for a hard
    // threshold to be meaningful (each query is 20 points of Hit@k). The
    // point of this test is the printed before/after comparison above; see
    // the life-58z.9 close-out for the actual observed numbers and what they
    // mean for flipping contextualize/QMD_RERANK_USE_CONTEXT defaults.
    expect(baselineRanks.length).toBe(evalQueries.length);
    expect(contextualRanks.length).toBe(evalQueries.length);
  });

  test("contextual does not regress Hit@3 below baseline on this fixture set", () => {
    // The one thing we DO assert: turning contextualization on should never
    // make recall worse on a fixture set explicitly designed for it to help.
    // If this fails, that's a real signal against flipping the defaults.
    expect(hitRateAtK(contextualRanks, 3)).toBeGreaterThanOrEqual(hitRateAtK(baselineRanks, 3));
  });
});
