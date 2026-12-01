// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MiniLM-JS Team
// Modified by MiniLM-JS Team, 2026-12-01 — browser/TypeScript rewrite of the GSQ-RCO packed inference path (see NOTICE).
/**
 * MiniYuanYuan tokenizer for the web runtime.
 *
 * Mirrors `miniyuanyuan_gsq_rco.data.tokenizer.MiniYuanYuanTokenizer`:
 * deterministic longest-match over an 8302-token vocabulary (`max_token_chars`
 * characters), literal special-token splitting, whitespace mapping
 * (`" " -> <space>`, `"\n" -> <newline>`, `"\t" -> <space>`), the
 * `<bos>[<user>ctx<sep>]<user>q<sep><assistant>` prompt template and
 * whitespace-restoring decode.
 *
 * The vocabulary comes from `tokenizer.json` as described in
 * `docs/web_format.md` section 4. No runtime dependencies.
 */

export interface TokenizerSpecials {
  [token: string]: number;
}

export interface TokenizerJSON {
  tokens: string[];
  specials?: TokenizerSpecials;
  max_token_chars?: number;
  ws_map?: Record<string, number>;
  [key: string]: unknown;
}

export interface ChatMessage {
  role: "system" | "user" | "assistant";
  content: string;
}

export interface DecodeOptions {
  skipSpecialTokens?: boolean;
  mapWhitespace?: boolean;
}

export interface EncodeOptions {
  bos?: boolean;
  eos?: boolean;
}

const FALLBACK_TOKENS: string[] = ["<pad>", "<unk>", "<bos>", "<eos>", "<sep>", "<user>", "<assistant>", "<system>", "<mask>", "<num>", "<space>", "<newline>"];
const FALLBACK_SPECIALS: TokenizerSpecials = {
  "<pad>": 0,
  "<unk>": 1,
  "<bos>": 2,
  "<eos>": 3,
  "<sep>": 4,
  "<user>": 5,
  "<assistant>": 6,
  "<system>": 7,
  "<mask>": 8,
  "<num>": 9,
  "<space>": 10,
  "<newline>": 11,
};

function escapeRegExp(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

export class MiniTokenizer {
  readonly tokens: string[];
  readonly specials: TokenizerSpecials;
  readonly maxTokenChars: number;
  readonly wsMap: Map<string, number>;
  private readonly tokenToId: Map<string, number>;
  private readonly specialIds: Set<number>;
  private readonly specialRegex: RegExp | null;
  readonly padId: number;
  readonly unkId: number;
  readonly bosId: number;
  readonly eosId: number;
  readonly sepId: number;
  readonly userId: number;
  readonly assistantId: number;
  readonly systemId: number;

  constructor(spec: TokenizerJSON) {
    if (!spec || !Array.isArray(spec.tokens) || spec.tokens.length === 0) {
      throw new Error("[tokenizer] tokens must be a non-empty array");
    }
    this.tokens = spec.tokens.slice();
    this.tokenToId = new Map();
    for (let i = 0; i < this.tokens.length; i++) {
      const token = this.tokens[i];
      if (typeof token !== "string" || token.length === 0) {
        throw new Error(`[tokenizer] invalid token at id ${i}`);
      }
      if (this.tokenToId.has(token)) throw new Error(`[tokenizer] duplicate token ${token}`);
      this.tokenToId.set(token, i);
    }
    const specials: TokenizerSpecials = {};
    for (const [token, id] of Object.entries(spec.specials ?? FALLBACK_SPECIALS)) {
      if (!Number.isInteger(id) || id < 0 || id >= this.tokens.length) {
        throw new Error(`[tokenizer] special ${token} has invalid id ${id}`);
      }
      if (this.tokens[id] !== token) {
        throw new Error(`[tokenizer] special ${token}@${id} does not match vocab`);
      }
      specials[token] = id;
    }
    this.specials = specials;
    this.specialIds = new Set(Object.values(specials));
    this.padId = specials["<pad>"] ?? 0;
    this.unkId = specials["<unk>"] ?? 1;
    this.bosId = specials["<bos>"] ?? 2;
    this.eosId = specials["<eos>"] ?? 3;
    this.sepId = specials["<sep>"] ?? 4;
    this.userId = specials["<user>"] ?? 5;
    this.assistantId = specials["<assistant>"] ?? 6;
    this.systemId = specials["<system>"] ?? 7;

    const ws = new Map<string, number>();
    const provided = spec.ws_map ?? { " ": this.tokenToId.get("<space>") ?? 10, "\n": this.tokenToId.get("<newline>") ?? 11, "\t": this.tokenToId.get("<space>") ?? 10 };
    for (const [char, id] of Object.entries(provided)) {
      if (!Number.isInteger(id) || id < 0 || id >= this.tokens.length) {
        throw new Error(`[tokenizer] ws_map entry ${JSON.stringify(char)} has invalid id`);
      }
      ws.set(char, id);
    }
    this.wsMap = ws;

    // Longest matching wins for specials appearing literally in user text.
    const specialNames = Object.keys(specials).sort((a, b) => b.length - a.length || a.localeCompare(b));
    this.specialRegex = specialNames.length
      ? new RegExp(specialNames.map(escapeRegExp).join("|"), "g")
      : null;

    const nonSpecialLengths = this.tokens
      .filter((token) => !(token in specials))
      .map((token) => token.length);
    const limit = typeof spec.max_token_chars === "number" ? spec.max_token_chars : (nonSpecialLengths.length ? Math.max(...nonSpecialLengths) : 1);
    this.maxTokenChars = Math.max(1, limit);
  }

  get vocabSize(): number {
    return this.tokens.length;
  }

  static fromJSON(source: string | TokenizerJSON): MiniTokenizer {
    const spec = typeof source === "string" ? (JSON.parse(source) as TokenizerJSON) : source;
    return new MiniTokenizer(spec);
  }

  /** Deterministic longest-match encode of a plain string. */
  encode(text: string, options: EncodeOptions = {}): number[] {
    if (typeof text !== "string") throw new TypeError("encode expects a string");
    const ids: number[] = [];
    if (text.length > 0) {
      if (this.specialRegex !== null && text.includes("<")) {
        this.specialRegex.lastIndex = 0;
        let cursor = 0;
        let match: RegExpExecArray | null;
        while ((match = this.specialRegex.exec(text)) !== null) {
          if (match.index > cursor) {
            this.encodePlain(text.slice(cursor, match.index), ids);
          }
          const id = this.tokenToId.get(match[0]);
          if (id === undefined) throw new Error(`[tokenizer] special escape failure ${match[0]}`);
          ids.push(id);
          cursor = match.index + match[0].length;
        }
        if (cursor < text.length) this.encodePlain(text.slice(cursor), ids);
      } else {
        this.encodePlain(text, ids);
      }
    }
    if (options.bos) ids.unshift(this.bosId);
    if (options.eos) ids.push(this.eosId);
    return ids;
  }

  private encodePlain(text: string, out: number[]): void {
    let index = 0;
    const total = text.length;
    while (index < total) {
      const char = text[index];
      const whitespace = this.wsMap.get(char);
      if (whitespace !== undefined) {
        out.push(whitespace);
        index += 1;
        continue;
      }
      const limit = Math.min(this.maxTokenChars, total - index);
      let matched = false;
      for (let length = limit; length > 0; length--) {
        const id = this.tokenToId.get(text.slice(index, index + length));
        if (id !== undefined) {
          out.push(id);
          index += length;
          matched = true;
          break;
        }
      }
      if (!matched) {
        out.push(this.unkId);
        index += 1;
      }
    }
  }

  /** Decode token ids; restores `<space>`/`<newline>` unless disabled. */
  decode(ids: Iterable<number>, options: DecodeOptions = {}): string {
    // Python's `decode` keeps special tokens unless asked to drop them.
    const skipSpecial = options.skipSpecialTokens === true;
    const mapWhitespace = options.mapWhitespace !== false;
    const parts: string[] = [];
    for (const raw of ids) {
      const id = Math.trunc(Number(raw));
      if (!Number.isInteger(id) || id < 0 || id >= this.tokens.length) continue;
      if (skipSpecial && this.specialIds.has(id)) continue;
      let token = this.tokens[id];
      if (mapWhitespace) {
        if (token === "<space>") token = " ";
        else if (token === "<newline>") token = "\n";
      }
      parts.push(token);
    }
    return parts.join("");
  }

  decodeTokens(ids: Iterable<number>): string[] {
    return Array.from(ids, (id) => this.tokens[Math.trunc(id)] ?? "<unk>");
  }

  /** `[bos] ([user]context[sep]) user question [sep] [assistant]` (web_format 4.4). */
  encodePrompt(question: string, context = "", withAssistantPrefix = true): number[] {
    const ids: number[] = [this.bosId];
    if (context) {
      ids.push(this.userId);
      ids.push(...this.encode(context));
      ids.push(this.sepId);
    }
    ids.push(this.userId);
    ids.push(...this.encode(question));
    ids.push(this.sepId);
    if (withAssistantPrefix) ids.push(this.assistantId);
    return ids;
  }

  /**
   * Multi-turn encoding matching the native deploy engine: every turn gets
   * `role + content + sep`, the final assistant prefix is appended, and a
   * trailing assistant message is treated as continuation (no `<sep>`).
   */
  encodeMessages(messages: ChatMessage[], context = "", withAssistantPrefix = true): number[] {
    if (!Array.isArray(messages) || messages.length === 0) {
      throw new Error("[tokenizer] messages must be a non-empty array");
    }
    const ids: number[] = [this.bosId];
    if (context) {
      ids.push(this.userId);
      ids.push(...this.encode(context));
      ids.push(this.sepId);
    }
    const last = messages.length - 1;
    messages.forEach((message, index) => {
      const role = String(message.role ?? "user").toLowerCase();
      const content = String(message.content ?? "");
      if (index === last && role === "assistant") {
        ids.push(this.assistantId);
        ids.push(...this.encode(content));
        return;
      }
      const roleId =
        role === "system"
          ? this.systemId
          : role === "assistant"
            ? this.assistantId
            : this.userId;
      ids.push(roleId);
      ids.push(...this.encode(content));
      ids.push(this.sepId);
      if (index === last && withAssistantPrefix) ids.push(this.assistantId);
    });
    return ids;
  }

  /** Truncate a prompt to `maxTokens`, keeping `<bos>` and the most recent tail. */
  truncatePrompt(ids: number[], maxTokens: number): number[] {
    if (ids.length <= maxTokens) return ids;
    const keep = Math.max(1, maxTokens - 1);
    return [ids[0], ...ids.slice(ids.length - keep)];
  }
}

/** Convenience factory mirroring `load_tokenizer` in the Python package. */
export function makeTokenizer(source: string | TokenizerJSON): MiniTokenizer {
  return MiniTokenizer.fromJSON(source);
}
