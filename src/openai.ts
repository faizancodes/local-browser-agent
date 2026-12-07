import { appendFileSync } from "node:fs";
import { config } from "./config.ts";
import { POLICY, fetchRetry, isTransient } from "./retry.ts";

// The cloud baseline's model calls: OpenAI's Responses API with a strict JSON schema, tried again
// after a busy or failing server. Nothing is stored with OpenAI (store: false).
//
// Responses are streamed. Cache reuse requires an identical rendered prefix and an
// eligible breakpoint; a cache key alone cannot make changing input cacheable.

const URL_ = "https://api.openai.com/v1/responses";

/** Model input and output prices in dollars per million tokens. */
export const PRICES: Record<string, [number, number]> = {
  "gpt-5.6-luna": [0.2, 1.2],
  "gpt-6-luna": [0.1, 0.5],
  "gpt-6-sol": [2, 10],
  "gpt-6.1-sol": [2, 10], // cached input $0.10 (0.05x), cache writes $2.50 (1.25x)
};

export type Effort = "none" | "low" | "medium" | "high";

export interface Usage {
  tokensIn: number;
  tokensOut: number;
  cachedIn?: number; // compatibility with the automation run logger
  cachedTokens?: number;
  cacheWriteTokens?: number;
  costUsd: number;
}

export interface RespondOptions {
  model: string;
  instructions: string;
  input: unknown[];
  format: unknown;
  maxOutputTokens?: number;
  effort?: Effort;
  cacheKey?: string;
}

interface ApiUsage {
  input_tokens: number;
  output_tokens: number;
  input_tokens_details?: {
    cached_tokens?: number;
    cache_write_tokens?: number;
  };
}

// GPT-6 models can write a short note to the user (phase "commentary") before the answer (phase
// "final_answer"); older models write one message with no phase
type OutputItem = {
  type: string;
  phase?: string;
  content?: { type: string; text?: string }[];
};

function answerText(output: OutputItem[] | undefined): string | null {
  const messages = (output ?? []).filter(o => o.type === "message");
  const m =
    messages.find(o => o.phase === "final_answer") ??
    messages.find(o => o.phase !== "commentary");
  return m?.content?.find(c => c.type === "output_text")?.text ?? null;
}

interface StreamEvent {
  type: string;
  delta?: string;
  output_index?: number;
  content_index?: number;
  item?: { type: string; phase?: string };
  response?: {
    id?: string;
    usage?: ApiUsage;
    model?: string;
    error?: { message?: string } | null;
    output?: OutputItem[];
  };
  error?: { message?: string };
}

async function post(body: string): Promise<Response> {
  if (!config.openaiKey) throw new Error("OPENAI_API_KEY is not set: the cloud baseline needs it");
  if (config.logModelRequests) appendFileSync(config.logModelRequests, body + "\n");
  // rate limits, server errors, timeouts and dropped connections tried again (retry.ts)
  return fetchRetry(
    "OpenAI responses",
    URL_,
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${config.openaiKey}`,
      },
      body,
    },
    {
      service: "OpenAI",
      timeoutMs: 90_000,
      policy: POLICY.model,
    }
  );
}

// GPT-6 models can run on in a note before the answer and use up the output budget without one:
// asked once more, which almost always gives the answer

/** Send a schema-constrained model request and account for every attempt. */
export async function respond<T>(
  opts: RespondOptions
): Promise<{ value: T; usage: Usage; resolvedModel?: string }> {
  try {
    return await respondOnce<T>(opts);
  } catch (error) {
    // a stream that broke off partway (a dropped connection, the server's own error): asked once more
    if (!(error instanceof NoAnswer || error instanceof CutOff)) {
      if (!isTransient(error)) throw error;
      return respondOnce<T>(opts);
    }
    const again = await respondOnce<T>(
      error instanceof CutOff
        ? { ...opts, maxOutputTokens: (opts.maxOutputTokens ?? 4000) * 4 }
        : opts
    );
    again.usage.tokensIn += error.usage.tokensIn;
    again.usage.tokensOut += error.usage.tokensOut;
    again.usage.cachedTokens =
      (again.usage.cachedTokens ?? 0) + (error.usage.cachedTokens ?? 0);
    again.usage.cachedIn = again.usage.cachedTokens;
    again.usage.cacheWriteTokens =
      (again.usage.cacheWriteTokens ?? 0) + (error.usage.cacheWriteTokens ?? 0);
    again.usage.costUsd += error.usage.costUsd;
    return again;
  }
}

/** Carries usage for a response that ended without a schema answer. */
class NoAnswer extends Error {
  constructor(
    message: string,
    public usage: Usage
  ) {
    super(message);
  }
}

class CutOff extends NoAnswer {}

const LEAKED =
  /\b(?:assistant|analysis|commentary|final) to=[\w.]+|<\|(?:im_start|im_end|start|end|channel|message|call|return|constrain)\|>/;

async function respondOnce<T>(
  opts: RespondOptions
): Promise<{ value: T; usage: Usage; resolvedModel?: string }> {
  const body = JSON.stringify({
    model: opts.model,
    instructions: opts.instructions,
    input: opts.input,
    reasoning: { effort: opts.effort ?? "none" },
    store: false,
    stream: true,
    max_output_tokens: opts.maxOutputTokens ?? 4000,
    text: { format: opts.format },
    ...(opts.cacheKey ? { prompt_cache_key: opts.cacheKey } : {}),
  });
  const res = await post(body);
  // only the answer's text: not a commentary note before it, and not a second message (the two
  // joined aren't one JSON value)
  const commentary = new Set<number>();
  let text = "";
  let first: { output: number; content: number } | null = null;
  let final: string | null = null;
  let fallback: string | null = null;
  let outline = ""; // what the reply held, for the error when there's no answer in it
  let usage: ApiUsage | undefined;
  let resolvedModel: string | undefined;
  let incomplete = false;
  const reader = res.body!.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let nl: number;
    while ((nl = buffer.indexOf("\n")) >= 0) {
      const line = buffer.slice(0, nl).trim();
      buffer = buffer.slice(nl + 1);
      if (!line.startsWith("data:")) continue;
      const data = line.slice(5).trim();
      if (!data || data === "[DONE]") continue;
      const ev = JSON.parse(data) as StreamEvent;
      if (ev.response?.model) resolvedModel = ev.response.model;
      if (
        ev.type === "response.output_item.added" &&
        ev.item?.phase === "commentary"
      )
        commentary.add(ev.output_index ?? -1);
      else if (ev.type === "response.output_text.delta" && ev.delta) {
        if (commentary.has(ev.output_index ?? 0)) continue;
        first ??= {
          output: ev.output_index ?? 0,
          content: ev.content_index ?? 0,
        };
        if (
          (ev.output_index ?? 0) !== first.output ||
          (ev.content_index ?? 0) !== first.content
        )
          continue;
        text += ev.delta;
      } else if (
        ev.type === "response.completed" ||
        ev.type === "response.incomplete"
      ) {
        incomplete = ev.type === "response.incomplete";
        usage = ev.response?.usage;
        const output = ev.response?.output;
        // the message that was streamed (its actions may already have run), else the answer
        const streamed = first
          ? output?.[first.output]?.content?.find(c => c.type === "output_text")
              ?.text
          : null;
        fallback = answerText(output);
        final = streamed ?? fallback;
        outline =
          (output ?? [])
            .map(
              o =>
                `${o.type}${o.phase ? `:${o.phase}` : ""}${o.content ? `(${o.content.map(c => `${c.type}:${(c.text ?? "").length}`).join(",")})` : ""}`
            )
            .join(" ") + ` [${ev.type}]`;
      } else if (ev.type === "response.failed" || ev.type === "error") {
        throw new Error(
          `OpenAI API error: ${ev.response?.error?.message ?? ev.error?.message ?? "the response failed"}`
        );
      }
    }
  }
  if (final) text = final;
  const u = usage ?? { input_tokens: 0, output_tokens: 0 };
  const [pin, pout] = PRICES[opts.model] ?? [0, 0];
  const cached = u.input_tokens_details?.cached_tokens ?? 0;
  const written = u.input_tokens_details?.cache_write_tokens ?? 0;
  if (cached < 0 || written < 0 || cached + written > u.input_tokens)
    throw new Error("Invalid prompt cache usage returned by model");
  const costUsd =
    ((u.input_tokens - cached - written) * pin +
      cached * pin * 0.1 +
      written * pin +
      u.output_tokens * pout) /
    1e6;
  const measured: Usage = {
    tokensIn: u.input_tokens,
    tokensOut: u.output_tokens,
    cachedIn: cached,
    cachedTokens: cached,
    cacheWriteTokens: written,
    costUsd,
  };
  if (!text)
    throw new NoAnswer(
      `The model returned no answer: ${outline || "nothing"}`,
      measured
    );
  let value: T;
  try {
    value = JSON.parse(text) as T;
  } catch (error) {
    // a message that isn't the answer (a note without a phase): the answer, if there is one
    try {
      if (!fallback || fallback === text) throw error;
      value = JSON.parse(fallback) as T;
    } catch (parseError) {
      if (incomplete)
        throw new CutOff(
          `The reply stopped at the output limit: ${String(parseError).slice(0, 120)}`,
          measured
        );
      throw parseError;
    }
  }
  if (LEAKED.test(text))
    throw new NoAnswer("The reply contained model markup", measured);
  return {
    value,
    resolvedModel,
    usage: measured,
  };
}
