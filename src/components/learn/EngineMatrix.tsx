/**
 * Chapter 15's figure: which serving engine documents which of the ideas
 * chapters 4 to 12 teach. A static, accessible table (Server Component):
 * every cell is a word as well as a mark, so colour is never the only
 * signal, and the table scrolls inside its own box on a phone.
 *
 * Every entry comes from the project's own README or documentation as
 * read on AS_OF (the sources are linked in the chapter). "Not stated"
 * means the pages read did not say so; it does not mean the engine lacks
 * the feature.
 */
export const AS_OF = "December 2026";

type Level = "yes" | "part" | "none";
type Cell = readonly [Level, string];

const COLUMNS = [
  { name: "Continuous batching", ch: "4" },
  { name: "Chunked prefill", ch: "4" },
  { name: "Paged KV cache", ch: "5" },
  { name: "Prefix caching", ch: "5" },
  { name: "Speculative decoding", ch: "7" },
  { name: "Quantisation", ch: "8" },
  { name: "Parallelism", ch: "9" },
  { name: "Disaggregated prefill / decode", ch: "11, 12" },
] as const;

const ROWS: readonly { engine: string; cells: readonly Cell[] }[] = [
  {
    engine: "vLLM",
    cells: [
      ["yes", "Yes"],
      ["yes", "Yes"],
      ["yes", "PagedAttention began here"],
      ["yes", "Block hashes"],
      ["yes", "n-gram, EAGLE and others"],
      ["yes", "FP8, INT4, INT8, GPTQ, AWQ, GGUF"],
      ["yes", "Tensor, pipeline, data, expert, context"],
      ["yes", "Documented as experimental"],
    ],
  },
  {
    engine: "SGLang",
    cells: [
      ["yes", "Scheduler with a selectable policy"],
      ["yes", "Chunk size is a setting"],
      ["part", "Radix tree of pages; page size 1 token by default"],
      ["yes", "RadixAttention"],
      ["yes", "EAGLE, EAGLE3, n-gram and others"],
      ["yes", "FP8, AWQ, GPTQ, FP8 KV cache"],
      ["yes", "Tensor, pipeline, data, expert"],
      ["yes", "Documented, with listed caveats"],
    ],
  },
  {
    engine: "TensorRT-LLM",
    cells: [
      ["yes", "In-flight batching"],
      ["yes", "Yes"],
      ["yes", "Paged KV cache"],
      ["yes", "KV cache block reuse"],
      ["yes", "EAGLE, MTP, n-gram"],
      ["yes", "FP8 (H100 and later), FP4 (B200)"],
      ["yes", "Tensor, pipeline, expert"],
      ["yes", "Documented as beta"],
    ],
  },
  {
    engine: "TGI (maintenance mode)",
    cells: [
      ["yes", "Yes"],
      ["none", "Not stated"],
      ["yes", "Listed as Paged Attention"],
      ["none", "Not stated"],
      ["yes", "Listed as speculation"],
      ["yes", "bitsandbytes, GPTQ, AWQ, Marlin, FP8"],
      ["yes", "Tensor"],
      ["none", "Not stated"],
    ],
  },
  {
    engine: "llama.cpp",
    cells: [
      ["yes", "Yes (llama-server)"],
      ["none", "Not stated"],
      ["none", "Not stated"],
      ["part", "Prompt caching, on by default"],
      ["yes", "Yes (llama-server)"],
      ["yes", "GGUF quantised formats"],
      ["none", "Not stated; multi-GPU builds exist"],
      ["none", "Not stated"],
    ],
  },
  {
    engine: "LMDeploy",
    cells: [
      ["yes", "Persistent batch"],
      ["yes", "Its term: dynamic split-and-fuse"],
      ["yes", "Blocked KV cache"],
      ["yes", "Automatic prefix caching"],
      ["none", "Not stated"],
      ["yes", "Weight-only 4-bit (AWQ); INT4 and INT8 KV"],
      ["yes", "Tensor"],
      ["yes", "For DeepSeek, via DLSlime and Mooncake"],
    ],
  },
  {
    engine: "MLC-LLM",
    cells: [
      ["yes", "Named in the project's 2024 engine post"],
      ["none", "Not stated"],
      ["none", "Not stated"],
      ["yes", "Named in the same post"],
      ["yes", "Named in the same post"],
      ["yes", "Configurable (docs page)"],
      ["none", "Not stated"],
      ["none", "Not stated"],
    ],
  },
];

const MARK: Record<Level, string> = { yes: "●", part: "◐", none: "○" };
const WORD: Record<Level, string> = {
  yes: "Documented",
  part: "Partly",
  none: "",
};

export function EngineMatrix(): JSX.Element {
  return (
    <figure
      data-testid="engine-matrix"
      className="my-8 min-w-0 rounded-lg border border-neutral-200 bg-neutral-50 p-4 dark:border-neutral-800 dark:bg-neutral-900"
    >
      <figcaption>
        <p className="font-mono text-[0.65rem] uppercase tracking-widest text-neutral-500 dark:text-neutral-400">
          Figure
        </p>
        <p className="mt-1 font-semibold text-neutral-900 dark:text-neutral-100">
          Which engine documents which idea (as of {AS_OF})
        </p>
        <p className="mt-1 text-xs text-neutral-600 dark:text-neutral-400">
          Each column is a technique from this site, with its chapter. Each cell
          is what the project&apos;s own README or documentation says.
          &ldquo;Not stated&rdquo; means the pages read did not say, not that
          the feature is absent.
        </p>
      </figcaption>
      <div
        role="region"
        aria-label="Engine and technique matrix"
        tabIndex={0}
        className="focus-ring relative mt-4 max-w-full overflow-x-auto rounded"
      >
        <table className="w-full min-w-[56rem] border-collapse text-left text-xs">
          <thead>
            <tr>
              <th
                scope="col"
                className="border-b border-neutral-300 px-2 py-2 font-semibold dark:border-neutral-700"
              >
                Engine
              </th>
              {COLUMNS.map((c) => (
                <th
                  key={c.name}
                  scope="col"
                  className="border-b border-neutral-300 px-2 py-2 align-bottom font-semibold dark:border-neutral-700"
                >
                  {c.name}
                  <span className="block font-mono text-[0.65rem] font-normal text-neutral-500 dark:text-neutral-400">
                    ch. {c.ch}
                  </span>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {ROWS.map((r) => (
              <tr key={r.engine}>
                <th
                  scope="row"
                  className="border-b border-neutral-200 px-2 py-2 align-top font-semibold dark:border-neutral-800"
                >
                  {r.engine}
                </th>
                {r.cells.map(([level, note], i) => (
                  <td
                    key={COLUMNS[i]!.name}
                    data-level={level}
                    className={`border-b border-neutral-200 px-2 py-2 align-top dark:border-neutral-800 ${
                      level === "none"
                        ? "text-neutral-500 dark:text-neutral-400"
                        : "text-neutral-900 dark:text-neutral-100"
                    }`}
                  >
                    <span aria-hidden className="mr-1">
                      {MARK[level]}
                    </span>
                    {WORD[level] && (
                      <span className="sr-only">{WORD[level]}: </span>
                    )}
                    {note}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <ul
        aria-label="Key"
        className="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-xs text-neutral-700 dark:text-neutral-300"
      >
        <li>● documented by the project</li>
        <li>◐ partly, or in a different form</li>
        <li>○ not stated in the pages read</li>
      </ul>
    </figure>
  );
}
