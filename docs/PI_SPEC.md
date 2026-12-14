# `pi` (`pi-coding-agent` 1.8.0) Model-Visible Interface Specification for `chardx`

This document specifies the **exact, byte-for-byte model-visible interface** of `pi-coding-agent` (as deployed via `pi-qwen4` in `/HARNESS`) so `chardx` can replace both Python `qwen4-harness` and Node `pi-coding-agent` without changing any prompt, tool schema, tool result format, confirmation gate, or Responses API wire contract seen by Qwen4.

## 0. Authoritative Sources Inspected

All strings, schemas, constants, and algorithms in this specification were extracted directly from:

- **Installed `pi-coding-agent` Nix store package:**
  `/nix/store/wzmf1wxknnjdpcdfrhj7xa2syg7iirr5-pi-coding-agent-1.8.0/lib/node_modules/pi-monorepo/`
  - `@earendil-works/pi-coding-agent` `v1.8.0` (`dist/core/system-prompt.js`, `dist/core/resource-loader.js`, `dist/core/skills.js`, `dist/core/defaults.js`, `dist/core/settings-manager.js`, `dist/core/settings-defaults.js`, `dist/core/agent-session.js`, `dist/core/sdk.js`, `dist/core/messages.js`, `dist/core/slash-commands.js`, `dist/core/bash-executor.js`, `dist/core/prompt-templates.js`, `dist/core/session-manager.js`, `dist/core/compaction/{compaction,branch-summarization,utils}.js`, `dist/core/tools/{index,read,write,edit,edit-diff,bash,grep,find,ls,truncate,path-utils,output-accumulator}.js`, `dist/utils/{paths,output-files,shell,text,mime,image-process,image-resize,image-resize-core}.js`, `dist/cli/file-processor.js`, `dist/modes/interactive/interactive-mode.js`)
  - `@earendil-works/pi-ai` `v1.8.0` (`dist/api/{openai-responses,openai-responses-shared,transform-messages,simple-options,constrained-sampling}.js`, `dist/utils/{transcript,text,validation}.js`, `dist/models.js`)
  - `@earendil-works/pi-agent-core` `v1.8.0` (`dist/agent-loop.js`)
- **Existing `/HARNESS` adapter and server:**
  - `/HARNESS/pi_extension/qwen4-stateful.ts`
  - `/HARNESS/pi_extension/confirm-writes.ts`
  - `/HARNESS/qwen4_harness/{qwen4_format.py,responses_api.py,server.py,manager.py,cli.py}`
  - `/HARNESS/nix/{pi-qwen4.nix,home-module.nix}`

---

## 1. System Prompt Specification

Source: `dist/core/system-prompt.js`, `dist/core/resource-loader.js`, `dist/core/skills.js`, `dist/core/agent-session.js`, `@earendil-works/pi-ai/dist/utils/text.js`.

### 1.1 Structured Sections & Assembly Algorithm

`pi` builds the system prompt as an ordered dictionary of named sections (`buildSystemPromptSections`), then joins all non-empty values with `"\n\n"` (`getSystemMessageText`):

1. `preamble` — raw text (NOT wrapped in XML tags).
2. Every other section `name` (matching `/^[a-z][a-z0-9_-]*$/`, excluding `"preamble"`) is wrapped as:
   ```text
   <{name}>
   {content}
   </{name}>
   ```
3. All sections are joined in exact insertion order with `"\n\n"`.

**Exact section insertion order (default mode, when no `customPrompt` / `SYSTEM.md` is present):**

1. `preamble`
2. `tools`
3. `rules`
4. `docs`
5. `addendum` *(optional — only if `APPEND_SYSTEM.md` or `--append-system-prompt` is non-empty)*
6. `project_context` *(optional — only if one or more `AGENTS.md`/`CLAUDE.md` files were discovered)*
7. `skills` *(optional — only if `skills.length > 0` after filtering `disableModelInvocation !== true` AND at least one of `"read"` or `"bash"` is in `selectedTools`)*
8. `cwd` *(always present)*
9. Any extension-supplied custom sections (`sections[name]`) in key order.

**When `customPrompt` (`SYSTEM.md` or `--system-prompt`) IS set:**
- `preamble` is set to `customPrompt`.
- Sections `tools`, `rules`, and `docs` are **omitted**.
- Sections `addendum`, `project_context`, `skills`, `cwd`, and custom sections are still appended in the same order.

**Important negative requirement (`pi 1.8.0`):**
- **NO current date/time** and **NO git branch/status** are injected into the system prompt in `pi 1.8.0`. (Omitted intentionally to keep the prompt prefix cache-stable across turns and sessions.)

### 1.2 Exact Section Contents

#### Section 1: `preamble` (verbatim)

```text
You are a coding assistant running inside pi, a coding agent harness. Help users inspect files, run commands, and modify code.
```

#### Section 2: `tools`

Let `declaredTools = selectedTools.filter(name => !hiddenTools.includes(name))`.
Let `visibleTools = declaredTools.filter(name => Boolean(toolSnippets[name]))`.

If `visibleTools.length > 0`:
```text
<tools>
- {name}: {toolSnippets[name]}
...

Additional tools may be available.
</tools>
```
If `visibleTools.length === 0`:
```text
<tools>
(none)

Additional tools may be available.
</tools>
```

**Default active tools in `pi 1.8.0`** (`DEFAULT_TOOL_NAMES` in `settings-manager.js` & `agent-session.js`):
```json
["read", "bash", "edit", "write"]
```
Optional built-in tools (registered in `createAllToolDefinitions`, inactive by default unless enabled via `--tools` or `defaultTools` setting):
`grep`, `find`, `ls` (and `powershell` on Windows only; `codemode` and `tool_search` are built-in extensions registered with `defaultActive: false`).

**Exact `promptSnippet` per built-in tool:**

| Tool | `promptSnippet` (verbatim) |
|---|---|
| `read` | `Read file contents` |
| `bash` | `Execute bash commands (ls, grep, find, etc.)` |
| `edit` | `Make precise file edits with exact text replacement, including multiple disjoint edits in one call` |
| `write` | `Create or overwrite files` |
| `grep` | `Search file contents for patterns (respects .gitignore)` |
| `find` | `Find files by glob pattern (respects .gitignore)` |
| `ls` | `List directory contents` |

#### Section 3: `rules` (`buildRules`)

Rules are accumulated in order, trimmed, deduplicated (first occurrence kept), and each formatted as `"- " + rule` joined by `"\n"`:

1. **Conditional shell file-ops rule** — added ONLY if `(hasBash || hasPowerShell) && !hasGrep && !hasFind && !hasLs`:
   - `hasBash && hasPowerShell`: `Use bash or PowerShell for file operations like listing, searching, and finding files`
   - `hasPowerShell` only: `Use PowerShell for file operations like listing, searching, and finding files`
   - `hasBash` only (Linux default): `Use bash for file operations like ls, rg, find`
   - *(If ANY of `grep`, `find`, or `ls` is in `declaredTools`, this rule is OMITTED.)*
2. **Per-tool guidelines** — iterate `name` in `declaredTools` order, append each guideline in `toolGuidelines[name]`:
   - `read`:
     - `Use read to examine files instead of cat or sed.`
   - `bash` *(only when `exposeSessionEnvironment` is true, which is the default)*:
     - `You can inspect PI_* environment variables for current model and session details.`
   - `edit`:
     - `Use edit for targeted changes. Batch changes to one file in a single call.`
     - `Each edits[].oldText must exactly and uniquely match the original file. Keep matches short and non-overlapping; merge nearby changes without including large unchanged regions.`
   - `write`:
     - `Use write only for new files or complete rewrites.`
   - `grep`, `find`, `ls`: *(none — empty guidelines array)*
3. **Additional `promptGuidelines`** (if any).
4. **Always-appended closing rules** (in exact order):
   - `Be concise in your responses`
   - `Show file paths clearly when working with files`

#### Section 4: `docs` (verbatim template)

```text
<docs>
Pi documentation (read only when the user asks about the harness itself, its SDK, extensions, themes, skills, or TUI):
- Main documentation: {README_PATH}
- Additional docs: {DOCS_PATH}
- Examples: {EXAMPLES_PATH} (extensions, custom tools, SDK)
- When reading pi docs or examples, resolve docs/... under Additional docs and examples/... under Examples, not the current working directory
- When asked about: extensions (docs/extensions.md, examples/extensions/), themes (docs/themes.md), skills (docs/skills.md), prompt templates (docs/prompt-templates.md), TUI components (docs/tui.md), keybindings (docs/keybindings.md), SDK integrations (docs/sdk.md), custom providers (docs/custom-provider.md), adding models (docs/models.md), packages (docs/packages.md), environment variables (docs/environment-variables.md), MCP servers (docs/mcp.md), codemode scripts and non-LLM models such as classifiers and image models (docs/codemode.md)
- Before implementing harness changes, read the relevant docs and examples in full, following related cross-references.
</docs>
```

> **Note for `chardx`:** In `pi`, `{README_PATH}`, `{DOCS_PATH}`, `{EXAMPLES_PATH}` resolve to `getPackageDir()/{README.md,docs,examples}` (overridable via `PI_PACKAGE_DIR`). For exact parity with `pi`, preserve the `<docs>` block verbatim using configured doc paths (or omit `<docs>` only if deliberately diverging from `pi`).

#### Section 5: `addendum` (optional)

Discovered from `.pi/APPEND_SYSTEM.md` (if project is trusted and file exists), else `~/.pi/agent/APPEND_SYSTEM.md` (if exists), or explicit `--append-system-prompt` entries joined by `"\n\n"`. UTF-8 BOM (`\uFEFF`) stripped.
```text
<addendum>
{appendSystemPrompt}
</addendum>
```

#### Section 6: `project_context` (optional)

**Discovery algorithm** (`loadProjectContextFiles` in `resource-loader.js`):
- Per-directory candidate filenames, checked in exact priority order (first existing regular file wins; at most 1 file per directory):
  1. `AGENTS.override.md`
  2. `AGENTS.md`
  3. `AGENTS.MD`
  4. `CLAUDE.md`
  5. `CLAUDE.MD`
- Strip leading UTF-8 BOM (`\uFEFF`) on read.
- Load order:
  1. Global agent dir (`~/.pi/agent/`, or `$PI_CODING_AGENT_DIR`) — pushed first.
  2. Walk from `cwd` upward via `dirname` until filesystem root (`parentDir === currentDir`), unshifting each found file so the final order is **root-most ancestor → ... → `cwd`**.
  3. Deduplicate by resolved path (`seenPaths`).
  4. **Linked git worktree shadowing:** If `cwd` is inside a linked git worktree nested inside the main repo root, and the worktree root itself has a context file, the main repo root's same-named context file is skipped so the same repo-level instructions aren't loaded twice.

**Exact rendering** (when `contextFiles.length > 0`):
```text
<project_context>
Project-specific instructions and guidelines:

<project_instructions path="{file1.path}">
{file1.content}
</project_instructions>

<project_instructions path="{file2.path}">
{file2.content}
</project_instructions>
</project_context>
```

#### Section 7: `skills` (optional)

**Discovery** (`skills.js`):
- Default directories: `~/.pi/agent/skills` and `{cwd}/.pi/skills` (plus configured/CLI paths).
- If a directory contains `SKILL.md`, treat it as a skill root (do not recurse); otherwise load direct `*.md` files at root and recurse into non-hidden, non-`node_modules` subdirectories respecting `.gitignore`/`.ignore`/`.fdignore`.
- Parse YAML frontmatter: `name` (fallback: parent dir name, max 64 chars `[a-z0-9-]`), `description` (required, max 1024 chars), `disable-model-invocation: true` (excludes from prompt; still invocable via `/skill:name`).

**Exact rendering** (`formatSkillsForPrompt` + `.trim()` inside `<skills>`):
Let `fileReadTool` be `"read"` if `"read"` is in `declaredTools`, else `"bash"` if `"bash"` is in `declaredTools`, else `"indirect"` if either is in `selectedTools` (hidden), else omit section.
```text
<skills>
The following skills provide specialized instructions for specific tasks.
{READ_INSTRUCTION}
Resolve relative paths against the skill's directory (parent of SKILL.md). Use absolute paths in tool calls.

<available_skills>
  <skill>
    <name>{xmlEscape(skill.name)}</name>
    <description>{xmlEscape(skill.description)}</description>
    <location>{xmlEscape(skill.filePath)}</location>
  </skill>
</available_skills>
</skills>
```
Where `{READ_INSTRUCTION}` is:
- `"read"`: `Use the read tool to load a skill's file when the task matches its description.`
- `"bash"`: `Use bash to load a skill's file when the task matches its description.`
- `"indirect"`: `Load a skill's file when the task matches its description.`

XML escaping replaces: `&` → `&amp;`, `<` → `&lt;`, `>` → `&gt;`, `"` → `&quot;`, `'` → `&apos;`.

#### Section 8: `cwd` (always present)

Backslashes normalized to forward slashes (`cwd.replace(/\\/g, "/")`):
```text
<cwd>
/workspace
</cwd>
```

### 1.3 Complete Rendered Example (Default 4-Tool Mode)

For `cwd = "/workspace"`, `selectedTools = ["read", "bash", "edit", "write"]`, one `AGENTS.md`, no skills:

```text
You are a coding assistant running inside pi, a coding agent harness. Help users inspect files, run commands, and modify code.

<tools>
- read: Read file contents
- bash: Execute bash commands (ls, grep, find, etc.)
- edit: Make precise file edits with exact text replacement, including multiple disjoint edits in one call
- write: Create or overwrite files

Additional tools may be available.
</tools>

<rules>
- Use bash for file operations like ls, rg, find
- Use read to examine files instead of cat or sed.
- You can inspect PI_* environment variables for current model and session details.
- Use edit for targeted changes. Batch changes to one file in a single call.
- Each edits[].oldText must exactly and uniquely match the original file. Keep matches short and non-overlapping; merge nearby changes without including large unchanged regions.
- Use write only for new files or complete rewrites.
- Be concise in your responses
- Show file paths clearly when working with files
</rules>

<docs>
Pi documentation (read only when the user asks about the harness itself, its SDK, extensions, themes, skills, or TUI):
- Main documentation: {README_PATH}
- Additional docs: {DOCS_PATH}
- Examples: {EXAMPLES_PATH} (extensions, custom tools, SDK)
- When reading pi docs or examples, resolve docs/... under Additional docs and examples/... under Examples, not the current working directory
- When asked about: extensions (docs/extensions.md, examples/extensions/), themes (docs/themes.md), skills (docs/skills.md), prompt templates (docs/prompt-templates.md), TUI components (docs/tui.md), keybindings (docs/keybindings.md), SDK integrations (docs/sdk.md), custom providers (docs/custom-provider.md), adding models (docs/models.md), packages (docs/packages.md), environment variables (docs/environment-variables.md), MCP servers (docs/mcp.md), codemode scripts and non-LLM models such as classifiers and image models (docs/codemode.md)
- Before implementing harness changes, read the relevant docs and examples in full, following related cross-references.
</docs>

<project_context>
Project-specific instructions and guidelines:

<project_instructions path="/workspace/AGENTS.md">
...contents of /workspace/AGENTS.md...
</project_instructions>
</project_context>

<cwd>
/workspace
</cwd>
```

*(Note: When `grep`, `find`, and `ls` are also enabled in `selectedTools`, they appear in `<tools>`, and `- Use bash for file operations like ls, rg, find` is omitted from `<rules>`.)*

---

## 2. Shared Tool Utilities (Path Resolution & Truncation)

### 2.1 Path Resolution (`path-utils.js`, `utils/paths.js`)

All file/directory tools normalize incoming `path` via `resolveToCwd(filePath, cwd)`:
1. Replace Unicode space characters `/[\u00A0\u2000-\u200A\u202F\u205F\u3000]/g` with ASCII `" "`.
2. Strip a single leading `"@"` if present (`@src/main.rs` → `src/main.rs`).
3. Expand `"~"` → `$HOME` and `"~/..."` → `join($HOME, rest)`.
4. If starting with `"file://"`, convert file URL to local path.
5. If absolute, normalize (`path.resolve(normalized)`); otherwise resolve relative to `cwd` (`path.resolve(cwd, normalized)`).

`read` additionally uses `resolveReadPathAsync`: if the resolved path does not exist, it checks macOS variants in order (space before `AM.`/`PM.` → `\u202F`, Unicode NFD normalization, `'` → `\u2019`, and NFD + `\u2019`) before falling back to the original resolved path.

### 2.2 Truncation Constants & Rules (`truncate.js`)

```text
DEFAULT_MAX_LINES    = 2000
DEFAULT_MAX_BYTES    = 51200   (50 * 1024 = 50KB)
GREP_MAX_LINE_LENGTH = 500     (UTF-16 code units / chars)
```

**`formatSize(bytes)` (exact):**
- `bytes < 1024`: `${bytes}B`
- `bytes < 1048576`: `${(bytes / 1024).toFixed(1)}KB` (e.g. `50.0KB`)
- `else`: `${(bytes / 1048576).toFixed(1)}MB`

**Line counting (`splitLinesForCounting`):**
- Empty string `""` → `0` lines.
- Otherwise `content.split("\n")`, dropping the final element if `content.endsWith("\n")`.

**`truncateHead(content, { maxLines = 2000, maxBytes = 51200 })`:**
- Used by `read`, `grep`, `find`, `ls`.
- If `totalLines <= maxLines && totalBytes <= maxBytes`: unchanged (`truncated: false`).
- Never returns partial lines.
- If `byteLength(lines[0]) > maxBytes`: returns `content: ""`, `truncated: true`, `truncatedBy: "bytes"`, `firstLineExceedsLimit: true`, `outputLines: 0`, `outputBytes: 0`.
- Otherwise collects complete lines `i = 0..maxLines-1` while `outputBytes + byteLength(line) + (i > 0 ? 1 : 0) <= maxBytes`. Sets `truncatedBy: "bytes"` if stopped by byte cap, else `"lines"`.

**`truncateTail(content, { maxLines = 2000, maxBytes = 51200 })`:**
- Used by `bash` (and user `!cmd` bash execution).
- If `totalLines <= maxLines && totalBytes <= maxBytes`: unchanged (`truncated: false`).
- Walks backwards from the last line up to `maxLines`, accumulating `byteLength(line) + (outputLines.length > 0 ? 1 : 0) <= maxBytes`.
- **Single over-long trailing line edge case:** If a line exceeds `maxBytes` AND (`outputLines.length === 0` OR (`!isBlankLine(line)` and every collected line after it is blank and `remainingBytes > 0`)), takes the last `remainingBytes` of that line aligned to a valid UTF-8 character boundary (advancing past leading UTF-8 continuation bytes `(b & 0xc0) === 0x80`) and sets `lastLinePartial: true`.

**`truncateLine(line, maxChars = 500)`:**
- Used by `grep`.
- If `line.length <= maxChars`: returns `{ text: line, wasTruncated: false }`.
- Otherwise returns `{ text: "${first_500_chars}... [truncated]", wasTruncated: true }`.

---

## 3. Built-In Tool Definitions & Exact Contracts

All wire schemas below are the **exact JSON objects** emitted by `convertResponsesTools` for the `qwen4` provider (`compat.supportsStrictMode` defaults to `false` in `openai-responses.js`, so `"strict"` is omitted and optional properties stay absent from `"required"`).

> **Default active set:** `["read", "bash", "edit", "write"]`.
> **Additional built-ins (available via `--tools` / config):** `grep`, `find`, `ls`.
> **Wire note:** On `qwen4`, `qwen4_format.py` wraps each Responses API `{ "type": "function", "name", "description", "parameters" }` as `{"type": "function", "function": {"name", "description", "parameters"}}` inside `<tools>...</tools>`.

---

### 3.1 `read`

**Wire tool definition:**
```json
{
  "type": "function",
  "name": "read",
  "description": "Read the contents of a file. Supports text files and images (jpg, png, gif, webp, bmp). Images are sent as attachments. For text files, output is truncated to 2000 lines or 50KB (whichever is hit first). Use offset/limit for large files. When you need the full file, continue with offset until complete.",
  "parameters": {
    "type": "object",
    "required": ["path"],
    "properties": {
      "path": {
        "type": "string",
        "description": "Path to the file to read (relative or absolute)"
      },
      "offset": {
        "type": "number",
        "description": "Line number to start reading from (1-indexed)"
      },
      "limit": {
        "type": "number",
        "description": "Maximum number of lines to read"
      }
    }
  }
}
```

**Execution & exact return/error strings:**
- Resolves `path` with `resolveReadPathAsync(path, cwd)` and checks readability (`R_OK`). OS errors (e.g. `ENOENT`, `EACCES`, `EISDIR`) reject and become error tool results.
- **Image detection (magic bytes, first 4100 bytes):**
  - JPEG: `FF D8 FF` (excluding JPEG-LS `FF D8 FF F7`) → `image/jpeg`
  - PNG: `89 50 4E 47 0D 0A 1A 0A` + valid `IHDR` and no `acTL` (non-animated) → `image/png`
  - GIF: `GIF87a` or `GIF89a` → `image/gif`
  - WebP: `RIFF....WEBP` → `image/webp`
  - BMP: `BM` + valid DIB header → `image/bmp` (converted to `image/png` with hint `[Image converted from image/bmp to image/png.]`)
- **Image auto-resize (`autoResizeImages = true` by default):**
  - Default limits: `maxWidth = 2000`, `maxHeight = 2000`, `maxBytes = 4.5 * 1024 * 1024` (base64 bytes), `jpegQuality = 80`.
  - If resized, appends hint:
    `[Image: original {origW}x{origH}, displayed at {w}x{h}. Multiply coordinates by {(origW / w).toFixed(2)} to map to original image.]`
  - Success content blocks:
    1. `{ type: "text", text: "Read image file [{mimeType}]" }` (plus `"\n" + hints.join("\n")` if hints exist)
    2. `{ type: "image", data: "<base64>", mimeType: "<mimeType>" }`
  - Failure to convert/resize returns text-only:
    - `Read image file [{mimeType}]\n[Image omitted: could not be converted to a supported inline image format.]`
    - `Read image file [{mimeType}]\n[Image omitted: could not be resized below the inline image size limit.]`
- **Text files:**
  - `startLine = offset ? Math.max(0, offset - 1) : 0` (`startLineDisplay = startLine + 1`).
  - Line count: `allLines = text.split("\n")` (note: a file ending with `\n` has `totalFileLines = N + 1` in `read.js`, matching `split("\n").length`!).
  - Out-of-bounds error (thrown → `isError: true`):
    `Offset {offset} is beyond end of file ({totalFileLines} lines total)`
  - Applies `limit` first (selecting `[startLine, min(startLine + limit, totalFileLines))`), then `truncateHead` (2000 lines / 50KB):
    - **Case 1 — `firstLineExceedsLimit`:**
      `[Line {startLineDisplay} is {formatSize(firstLineBytes)}, exceeds 50.0KB limit. Use bash: sed -n '{startLineDisplay}p' {path} | head -c 51200]`
    - **Case 2 — `truncated` by `"lines"`:**
      `{content}\n\n[Showing lines {startLineDisplay}-{endLineDisplay} of {totalFileLines}. Use offset={nextOffset} to continue.]`
    - **Case 3 — `truncated` by `"bytes"`:**
      `{content}\n\n[Showing lines {startLineDisplay}-{endLineDisplay} of {totalFileLines} (50.0KB limit). Use offset={nextOffset} to continue.]`
    - **Case 4 — not truncated, but user `limit` stopped before EOF (`remaining = totalFileLines - (startLine + userLimitedLines) > 0`):**
      `{content}\n\n[{remaining} more lines in file. Use offset={nextOffset} to continue.]`
    - **Case 5 — complete:**
      `{content}` (no suffix, no line numbers prepended!)
  - Abort error: `Operation aborted`

---

### 3.2 `write`

**Wire tool definition:**
```json
{
  "type": "function",
  "name": "write",
  "description": "Write content to a file. Creates the file if it doesn't exist, overwrites if it does. Automatically creates parent directories.",
  "parameters": {
    "type": "object",
    "required": ["path", "content"],
    "properties": {
      "path": {
        "type": "string",
        "description": "Path to the file to write (relative or absolute)"
      },
      "content": {
        "type": "string",
        "description": "Content to write to the file"
      }
    }
  }
}
```

**Execution & exact return/error strings:**
- Resolves `path` via `resolveToCwd(path, cwd)`.
- Serialized per resolved file path via an async file-mutation queue.
- Creates parent directories (`mkdir -p`) and writes UTF-8 `content`.
- **Success return text:**
  `Successfully wrote to {path}` *(uses the original argument `path`, NOT the resolved absolute path)*
- **Abort error:** `Operation aborted`

---

### 3.3 `edit`

**Wire tool definition:**
```json
{
  "type": "function",
  "name": "edit",
  "description": "Edit a single file using exact text replacement. Every edits[].oldText must match a unique, non-overlapping region of the original file. If two changes affect the same block or nearby lines, merge them into one edit instead of emitting overlapping edits. Do not include large unchanged regions just to connect distant changes.",
  "parameters": {
    "type": "object",
    "required": ["path", "edits"],
    "properties": {
      "path": {
        "type": "string",
        "description": "Path to the file to edit (relative or absolute)"
      },
      "edits": {
        "type": "array",
        "items": {
          "type": "object",
          "required": ["oldText", "newText"],
          "properties": {
            "oldText": {
              "type": "string",
              "description": "Exact text for one targeted replacement. It must be unique in the original file and must not overlap with any other edits[].oldText in the same call."
            },
            "newText": {
              "type": "string",
              "description": "Replacement text for this targeted edit."
            }
          }
        },
        "description": "One or more targeted replacements. Each edit is matched against the original file, not incrementally. Do not include overlapping or nested edits. If two changes touch the same block or nearby lines, merge them into one edit instead."
      }
    }
  }
}
```

**Argument pre-normalization (`prepareEditArguments` — runs BEFORE schema validation!):**
1. If `args.edits` is a JSON string, try `JSON.parse(args.edits)`: if array → use it; if single `{ oldText: string, newText: string }` → wrap in `[parsed]`.
2. If `args.edits` is a single `{ oldText: string, newText: string }` object → wrap in `[args.edits]`.
3. Legacy compatibility: if top-level `args.oldText` and `args.newText` are both strings, append `{ oldText, newText }` to `edits` and remove top-level `oldText`/`newText`.

**Matching, line endings, BOM, and fuzzy fallback (`edit-diff.js`):**
1. Checks `R_OK | W_OK` on resolved path.
2. Strips leading UTF-8 BOM (`\uFEFF`) before matching and re-prepends it on write.
3. Normalizes file content and all `oldText`/`newText` to LF (`\r\n` → `\n`, `\r` → `\n`) for matching.
4. For each edit, tries **exact match** first (`indexOf`). If not found, falls back to **fuzzy match** (`normalizeForFuzzyMatch`):
   - Unicode `NFKC`
   - Strip trailing whitespace (`trimEnd()`) on every line
   - Smart single quotes `[\u2018\u2019\u201A\u201B]` → `'`
   - Smart double quotes `[\u201C\u201D\u201E\u201F]` → `"`
   - Unicode dashes/minus `[\u2010-\u2015\u2212]` → `-`
   - Special spaces `[\u00A0\u2002-\u200A\u202F\u205F\u3000]` → `" "`
   - If ANY edit uses fuzzy matching, all edits match against the fuzzy-normalized content, and replacements are widened to full touched lines so untouched lines keep their exact original bytes.
5. Uniqueness is checked by counting occurrences in fuzzy-normalized content (`countOccurrences > 1` rejects).
6. All edits are matched against the **original** file (not incrementally), sorted by `matchIndex`, checked for overlap (`prev.matchIndex + prev.matchLength > curr.matchIndex`), and spliced in reverse offset order.
7. Preserves original CRLF/CR line endings on untouched lines; new text inherits the line ending of the line where each replacement starts.

**Exact return & error strings:**
- **Success return text:**
  `Successfully replaced {edits.length} block(s) in {path}.`
- **Error strings (all thrown → `isError: true`):**
  - Empty `edits` array:
    `Edit tool input is invalid. edits must contain at least one replacement.`
  - File access error:
    `Could not edit file: {path}. Error code: {err.code}.` *(or `{String(err)}.` if no `.code`)*
  - Empty `oldText`:
    - `totalEdits === 1`: `oldText must not be empty in {path}.`
    - `totalEdits > 1`: `edits[{i}].oldText must not be empty in {path}.`
  - Not found:
    - `totalEdits === 1`: `Could not find the exact text in {path}. The old text must match exactly including all whitespace and newlines.`
    - `totalEdits > 1`: `Could not find edits[{i}] in {path}. The oldText must match exactly including all whitespace and newlines.`
  - Multiple matches:
    - `totalEdits === 1`: `Found {occurrences} occurrences of the text in {path}. The text must be unique. Please provide more context to make it unique.`
    - `totalEdits > 1`: `Found {occurrences} occurrences of edits[{i}] in {path}. Each oldText must be unique. Please provide more context to make it unique.`
  - Overlapping edits:
    `edits[{prev.editIndex}] and edits[{curr.editIndex}] overlap in {path}. Merge them into one edit or target disjoint regions.`
  - No-op edit (`baseContent === newContent`):
    - `totalEdits === 1`: `No changes made to {path}. The replacement produced identical content. This might indicate an issue with special characters or the text not existing as expected.`
    - `totalEdits > 1`: `No changes made to {path}. The replacements produced identical content.`
  - Abort: `Operation aborted`

---

### 3.4 `bash`

**Wire tool definition:**
```json
{
  "type": "function",
  "name": "bash",
  "description": "Execute a bash command in the current working directory. Returns stdout and stderr. Output is truncated to last 2000 lines or 50KB (whichever is hit first). If truncated, full output is saved to a temp file. Optionally provide a timeout in seconds.",
  "parameters": {
    "type": "object",
    "required": ["command"],
    "properties": {
      "command": {
        "type": "string",
        "description": "Shell command to execute"
      },
      "timeout": {
        "type": "number",
        "description": "Timeout in seconds (optional, no default timeout)"
      }
    }
  }
}
```

**Execution details:**
- Shell resolution on Unix: custom `shellPath` → `/bin/bash` → `bash` on `PATH` → `sh`, invoked as `[shell, "-c", command]`.
- Spawned detached (new process group on Unix) with `stdin: ignore`, `stdout: pipe`, `stderr: pipe` (both merged into a single chronological output stream).
- Timeout/abort kills the entire process group (`kill(-pid, SIGKILL)`).
- Prepends `~/.pi/agent/bin` to `PATH` if not already present.
- **Session environment variables** (always stripped first, then set when `exposeSessionEnvironment` is true, which is default):
  - `PI_SESSION_ID`: current session ID
  - `PI_SESSION_FILE`: session file path (if persisted)
  - `PI_PROVIDER`: active provider ID (e.g. `qwen4`)
  - `PI_MODEL`: active model ID (e.g. `qwen4-35b-a3b-compact`)
  - `PI_REASONING_LEVEL`: current thinking level (e.g. `medium`, `high`, `off`)
- **Output truncation (`OutputAccumulator` + `truncateTail`):**
  - Keeps last `2000` lines or `50KB` (51200 bytes), whichever is hit first.
  - When total output exceeds 50KB or 2000 lines, saves full raw output to `{os.tmpdir()}/pi-bash-{16_random_hex}.log` (mode `0o600`, exclusive `wx`).
  - Note: Does NOT strip ANSI codes in the `bash` tool (only interactive `!cmd` in `bash-executor.js` strips ANSI/CR).
- **Signal termination exit code:** `exitCode ?? (signalCode ? 128 + signalNumber : 1)`.

**Exact return & error strings:**
- Base output text when empty (on normal exit): `(no output)`
- **Truncation notice** (appended with `"\n\n"` when truncated, where `fullOutput` is `Full output: {tempPath}` or `Could not save the full output: {err}`):
  - `lastLinePartial`:
    `\n\n[Showing last {formatSize(outputBytes)} of line {startLine} (line is {formatSize(lastLineBytes)}). {fullOutput}]`
  - `truncatedBy === "lines"`:
    `\n\n[Showing lines {startLine}-{endLine} of {totalLines}. {fullOutput}]`
  - `truncatedBy === "bytes"`:
    `\n\n[Showing lines {startLine}-{endLine} of {totalLines} (50.0KB limit). {fullOutput}]`
  *(where `startLine = totalLines - outputLines + 1`, `endLine = totalLines`)*
- **Exit code 0:** returns `{ content: [{ type: "text", text: outputText }], isError: false }`.
- **Non-zero exit code:** returns `{ content: [{ type: "text", text: "{outputText}\n\nCommand exited with code {exitCode}" }], isError: true }`.
- **Thrown errors (`isError: true`):**
  - Invalid timeout (`!isFinite(t) || t <= 0`): `Invalid timeout: must be a finite number of seconds`
  - Timeout > `2147483.647` s: `Invalid timeout: maximum is 2147483.647 seconds`
  - Missing cwd: `Working directory does not exist: {cwd}\nCannot execute bash commands.`
  - Aborted (with partial output if non-empty): `{text ? text + "\n\n" : ""}Command aborted`
  - Timed out:
    - Normal: `{text ? text + "\n\n" : ""}Command timed out after {timeout} seconds`
    - Shell exited before deadline but background process kept pipes open:
      `{text ? text + "\n\n" : ""}Command timed out after {timeout} seconds. The shell exited with code {code} after {secs} seconds, but background processes it started kept writing output until the timeout.`
  - Null exit code: `{outputText}\n\nCommand terminated without an exit code`

---

### 3.5 `grep` *(optional built-in; not in default 4-tool set)*

**Wire tool definition:**
```json
{
  "type": "function",
  "name": "grep",
  "description": "Search file contents for a pattern. Returns matching lines with file paths and line numbers. Respects .gitignore. Output is truncated to 100 matches or 50KB (whichever is hit first). Long lines are truncated to 500 chars.",
  "parameters": {
    "type": "object",
    "required": ["pattern"],
    "properties": {
      "pattern": {
        "type": "string",
        "description": "Search pattern (regex or literal string)"
      },
      "path": {
        "type": "string",
        "description": "Directory or file to search (default: current directory)"
      },
      "glob": {
        "type": "string",
        "description": "Filter files by glob pattern relative to path, e.g. 'src/**/*.ts'. Without '/', e.g. '*.ts', it matches file names at any depth"
      },
      "ignoreCase": {
        "type": "boolean",
        "description": "Case-insensitive search (default: false)"
      },
      "literal": {
        "type": "boolean",
        "description": "Treat pattern as literal string instead of regex (default: false)"
      },
      "context": {
        "type": "number",
        "description": "Number of lines to show before and after each match (default: 0)"
      },
      "limit": {
        "type": "number",
        "description": "Maximum number of matches to return (default: 100)"
      }
    }
  }
}
```

**Execution & exact return/error strings:**
- Uses `rg` (ripgrep) with flags: `--no-config --json --line-number --color=never --hidden` + optional `--ignore-case`, `--fixed-strings`, `--glob <glob_without_leading_dot_slash>`, `--context <N>`, `--`, `<pattern>`, `"."` (with `cwd = searchPath` if directory) or `<searchPath>` (if file).
- `effectiveLimit = Math.max(1, Math.floor(limit ?? 100))`.
- Path formatting: relative POSIX path under `searchPath` if directory, else `basename(filePath)`.
- Each line strips trailing `\r?\n?`, truncates to 500 chars with `... [truncated]`, and formats as:
  - Match line: `{relativePath}:{lineNumber}: {truncatedText}`
  - Context line: `{relativePath}-{lineNumber}- {truncatedText}`
- Byte cap: `truncateHead(rawOutput, { maxLines: MAX_SAFE_INTEGER, maxBytes: 51200 })`.
- **Zero matches (not an error):** `No matches found`
- **Notices** (joined by `". "` inside `\n\n[...]`):
  1. Match limit reached (only if an additional match exists beyond `effectiveLimit`):
     `{effectiveLimit} matches limit reached. Use limit={effectiveLimit * 2} for more, or refine pattern`
  2. Byte limit reached:
     `50.0KB limit reached`
  3. Any line > 500 chars:
     `Some lines truncated to 500 chars. Use read tool to see full lines`
- **Errors:**
  - `ripgrep (rg) is not available and could not be downloaded`
  - `Path not found: {searchPath}`
  - `Failed to run ripgrep: {err.message}`
  - `stderr.trim() || "ripgrep exited with code {code}"` (when exit code is neither 0 nor 1)
  - `Operation aborted`

---

### 3.6 `find` *(optional built-in; not in default 4-tool set)*

**Wire tool definition:**
```json
{
  "type": "function",
  "name": "find",
  "description": "Search for files by glob pattern. Returns matching file paths relative to the search directory. Respects .gitignore. Output is truncated to 1000 results or 50KB (whichever is hit first).",
  "parameters": {
    "type": "object",
    "required": ["pattern"],
    "properties": {
      "pattern": {
        "type": "string",
        "description": "Glob pattern relative to the search directory, e.g. 'src/**/*.ts'. Without '/', e.g. '*.ts', it matches file names at any depth"
      },
      "path": {
        "type": "string",
        "description": "Directory to search in (default: current directory)"
      },
      "limit": {
        "type": "number",
        "description": "Maximum number of results (default: 1000)"
      }
    }
  }
}
```

**Execution & exact return/error strings:**
- Uses `fd` with `--color=never --hidden`, plus `--no-require-git` if no `.git` ancestor exists, `--glob --max-results {effectiveLimit + 1}`, plus `--full-path` (and escaped `{searchPath}/` prefix + `--ignore-case` for all-lowercase patterns) when pattern contains `/`. Drops leading `./`.
- `effectiveLimit = Math.max(1, Math.floor(limit ?? 1000))`.
- Results are relativized to `searchPath` with POSIX `/` separators (preserving trailing `/` on directories) and joined by `"\n"`.
- Byte cap: `truncateHead(..., { maxLines: MAX_SAFE_INTEGER, maxBytes: 51200 })`.
- **Zero matches (not an error):** `No files found matching pattern`
- **Notices** (joined by `". "` inside `\n\n[...]`):
  1. Result limit reached (`> effectiveLimit` matches exist):
     `{effectiveLimit} results limit reached. Use limit={effectiveLimit * 2} for more, or refine pattern`
  2. Byte limit reached:
     `50.0KB limit reached`
- **Errors:**
  - `fd is not available and could not be downloaded`
  - `Path not found: {searchPath}`
  - `Failed to run fd: {err.message}`
  - `stderr.trim() || "fd exited with code {code}"`
  - `Operation aborted`

---

### 3.7 `ls` *(optional built-in; not in default 4-tool set)*

**Wire tool definition:**
```json
{
  "type": "function",
  "name": "ls",
  "description": "List directory contents. Returns entries sorted alphabetically, with '/' suffix for directories. Includes dotfiles. Output is truncated to 500 entries or 50KB (whichever is hit first).",
  "parameters": {
    "type": "object",
    "properties": {
      "path": {
        "type": "string",
        "description": "Directory to list (default: current directory)"
      },
      "limit": {
        "type": "number",
        "description": "Maximum number of entries to return (default: 500)"
      }
    }
  }
}
```
*(Notice: `ls` has NO `"required"` key in its JSON Schema because both `path` and `limit` are optional.)*

**Execution & exact return/error strings:**
- `effectiveLimit = Math.max(1, Math.floor(limit ?? 500))`.
- Reads all entries (including dotfiles), sorts case-insensitively (`a.toLowerCase().localeCompare(b.toLowerCase())`), stats each entry (skipping entries that fail `stat`), appends `"/"` to directories.
- **Empty directory:** `(empty directory)`
- Byte cap: `truncateHead(results.join("\n"), { maxLines: MAX_SAFE_INTEGER, maxBytes: 51200 })`.
- **Notices** (joined by `". "` inside `\n\n[...]`):
  1. Entry limit reached:
     `{effectiveLimit} entries limit reached. Use limit={effectiveLimit * 2} for more`
  2. Byte limit reached:
     `50.0KB limit reached`
- **Errors:**
  - `Path not found: {dirPath}`
  - `Not a directory: {dirPath}`
  - `Cannot read directory: {err.message}`
  - `Operation aborted`

---

### 3.8 Agent-Loop Tool Pipeline & Error Messages (`agent-loop.js`, `validation.js`)

When the assistant returns tool calls:
- **If `stopReason === "length"`** (response truncated by output token limit): NO tool calls are executed. Every tool call receives an error result:
  `Tool call "{name}" was not executed: the response hit the output token limit, so its arguments may be truncated. Re-issue the tool call with complete arguments.`
- **Tool not found:**
  `Tool {name} not found`
- **JSON parse error on arguments:**
  `Invalid arguments for tool "{name}": {argumentsError}`
- **JSON Schema validation failure** (runs after `prepareArguments` + type coercion `"42"` → `42`, `null` for optional, etc.):
  ```text
  Validation failed for tool "{name}":
    - {dotted.path}: {error.message}

  Received arguments:
  {JSON.stringify(args, null, 2)}
  ```
- **Blocked by `beforeToolCall` / confirmation gate:**
  `{beforeResult.reason || "Tool execution was blocked"}`
- **Aborted before or during execution:**
  `Operation aborted`
- **Orphaned tool calls** (injected by `transformMessages` if an assistant tool call lacks a matching tool result):
  `No result provided`
- **Empty tool output** (when converting to Responses API `function_call_output`):
  `(no tool output)` (or `(see attached image)` if image-only and model lacks vision)
- **Important wire detail:** OpenAI Responses API `function_call_output` has **no `is_error` boolean field** — error messages are sent verbatim as the `output` string.

---

## 4. OpenAI Responses API (`/v1/responses`) & Stateful Delta Protocol

Sources: `@earendil-works/pi-ai/dist/api/{openai-responses,openai-responses-shared,simple-options,transform-messages}.js`, `/HARNESS/pi_extension/qwen4-stateful.ts`, `/HARNESS/qwen4_harness/{qwen4_format.py,responses_api.py,server.py}`.

### 4.1 Model & Provider Registration (`qwen4-stateful.ts`, `pi-qwen4.nix`)

| Field | Default Value | Env Var Override |
|---|---|---|
| `provider` | `"qwen4"` | `QWEN4_PROVIDER_ID` |
| `baseUrl` | `"http://127.0.0.1:8787/v1"` | `QWEN4_HARNESS_URL` |
| `apiKey` | `"local"` | `QWEN4_API_KEY` |
| `api` | `"openai-responses"` | *(fixed)* |
| `model.id` | `"qwen4-35b-a3b-compact"` | `QWEN4_MODEL_ID` |
| `model.name` | `"Qwen4-35B-A3B Compact (local)"` | *(fixed)* |
| `model.reasoning` | `true` | *(fixed)* |
| `model.input` | `["text", "image"]` | *(fixed)* |
| `model.contextWindow` | `32768` | `QWEN4_CONTEXT_WINDOW` |
| `model.maxTokens` | `8192` | `QWEN4_MAX_TOKENS` |
| `model.cost` | `{ input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }` | *(fixed)* |

### 4.2 Request Body Structure (`POST /v1/responses`)

#### Turn 1 (Initial Full Request — no `previous_response_id`)

Generated by `pi-ai` (`openai-responses.js:buildParams`) and mutated by `qwen4-stateful.ts` (`store: true`):

```json
{
  "model": "qwen4-35b-a3b-compact",
  "input": [
    {
      "role": "developer",
      "content": "<exact rendered system prompt from Section 1>"
    },
    {
      "role": "user",
      "content": [
        { "type": "input_text", "text": "<user message text>" }
      ]
    }
  ],
  "tools": [
    {
      "type": "function",
      "name": "read",
      "description": "...",
      "parameters": { ... }
    }
  ],
  "stream": true,
  "store": true,
  "max_output_tokens": 8192,
  "reasoning": {
    "effort": "medium",
    "summary": "auto"
  },
  "include": ["reasoning.encrypted_content"],
  "prompt_cache_key": "<session-id>"
}
```

**Critical wire details:**
1. **`instructions` vs `input[0]` (`role: "developer"`):**
   - `pi-ai`'s `openai-responses.js` does **NOT** send a top-level `instructions` field. Because `model.reasoning === true` and `compat.supportsDeveloperRole` defaults to `true`, it emits the system prompt as `input[0] = { "role": "developer", "content": "<system prompt>" }`.
   - In `qwen4_format.py`, BOTH top-level `instructions` and `input` items with `role` in `("system", "developer")` compile to the **exact same Qwen4 token sequence**: `<|im_start|>system\n{text}<|im_end|>\n` right after the mandatory Qwen4 header system block.
   - `chardx` client SHOULD emit `{ "role": "developer", "content": "<system prompt>" }` as `input[0]` on full requests (and omit `instructions`), while `chardx` server MUST accept both `instructions` and `role: "developer"|"system"` items in `input` identically.
2. **Reasoning effort mapping:**
   - `pi` default `DEFAULT_THINKING_LEVEL = "medium"`.
   - `pi-ai`'s `clampThinkingLevel` for a custom reasoning model with no `thinkingLevelMap` maps:
     `off -> off`, `minimal -> minimal`, `low -> low`, `medium -> medium`, `high -> high`, `xhigh -> high`, `max -> high`.
   - When `thinkingLevel === "off"`, `openai-responses.js` sends `"reasoning": { "effort": "none" }` (and omits `include`).
   - Otherwise it sends `"reasoning": { "effort": "<level>", "summary": "auto" }` and `"include": ["reasoning.encrypted_content"]`.
   - `qwen4_format.py:normalize_effort` maps Responses API `reasoning.effort` → Qwen4 effort:
     - `"off"`, `"none"`, `"false"` → `"off"`
     - `"minimal"`, `"low"` → `"low"`
     - `"medium"`, `"high"` → `"high"` *(default)*
     - `"xhigh"` → `"xhigh"`
3. **`max_output_tokens` clamping (`simple-options.js` + `openai-responses.js`):**
   - `margin = max(4096, ceil(estimatedInputTokens * 0.15))`
   - `room = contextWindow - estimatedInputTokens - margin`
   - If `room < 32768`: `room = min(32768, contextWindow - estimatedInputTokens - 4096)`
   - `maxTokens = min(model.maxTokens, max(1, room))`
   - `params.max_output_tokens = max(maxTokens, 16)` (`OPENAI_RESPONSES_MIN_OUTPUT_TOKENS = 16`).
4. **Images in `user` messages and `function_call_output`:**
   - User content item: `{ "type": "input_image", "detail": "auto", "image_url": "data:{mimeType};base64,{base64Data}" }`.
   - Tool result (`function_call_output`):
     - If text-only (no images, or model lacks `"image"`): `output` is a plain `string`.
     - If images present AND model supports `"image"`: `output` is an array `[ { "type": "input_text", "text": "..." }, { "type": "input_image", "detail": "auto", "image_url": "data:{mimeType};base64,{base64Data}" }, ... ]`.
5. **Replayed assistant turn items (used ONLY during full-history fallback rebuilds when `previous_response_id` cannot be resumed):**
   - Thinking block (when `thinkingSignature` present): raw parsed JSON of the previous `reasoning` item:
     `{ "id": "rs_...", "type": "reasoning", "status": "completed", "summary": [{ "type": "summary_text", "text": "..." }] }`
   - Text block:
     `{ "type": "message", "role": "assistant", "content": [{ "type": "output_text", "text": "...", "annotations": [] }], "status": "completed", "id": "msg_..." }`
   - Tool call block (`toolCall.id` is stored internally as `"{call_id}|{fc_id}"`; split on `"|"`):
     `{ "type": "function_call", "id": "fc_...", "call_id": "call_...", "name": "<tool>", "status": "completed", "arguments": "<JSON string>" }`
   - Tool result item:
     `{ "type": "function_call_output", "call_id": "call_...", "output": "<string or content-part array>" }`
   - Errored/aborted assistant messages (`stopReason === "error" || "aborted"`) are **skipped** on replay.

#### Turn 2+ (Stateful Delta Request via `qwen4-stateful.ts`)

Algorithm implemented in `before_provider_request` (`qwen4-stateful.ts` lines 378–434):

1. Set `store: true`.
2. Locate `lastRespId` (`findLatestBranchResponseId`):
   - Walk active session branch backwards from leaf to root.
   - If encountering a `compaction` or `branch_summary` entry first → return `null` (must rebuild full input).
   - At the most recent assistant message: if `msg.provider !== PROVIDER_ID` → return `null`; else return `msg.responseId || msg.response_id || null`.
3. If `lastRespId` is present, find `lastAssistantIdx` in the rendered `input` array where `isAssistantPayloadItem(item)` is true:
   - `item.role === "assistant" || item.type === "reasoning" || item.type === "function_call"`.
4. Slice `delta = lastAssistantIdx >= 0 ? input.slice(lastAssistantIdx + 1) : []`.
   - For a tool-result turn, `delta` is `[ { "type": "function_call_output", "call_id": "call_...", "output": "..." }, ... ]`.
   - For a follow-up user turn, `delta` is `[ { "role": "user", "content": [{ "type": "input_text", "text": "..." }] } ]`.
5. If `delta.length > 0`, probe `HEAD /v1/responses/{encodeURIComponent(lastRespId)}` with a **250 ms timeout**:
   - **HTTP 200 OK:** Send stateful delta request:
     - `previous_response_id = lastRespId`
     - `input = delta`
     - Delete `instructions` (if present)
     - **Keep `tools`** in the payload (server does NOT re-inject `<tools>` into KV/GDN prompt on delta turns, but uses `tools` JSON Schemas to coerce Qwen4 XML parameter types: integer/number/boolean/array/object!).
   - **HTTP 404 or timeout/error:** Delete `previous_response_id` and send the full `input` array (clean fallback rebuild when checkpoint was evicted or daemon restarted).

### 4.3 SSE Response Event Sequence (`responses_api.py` ↔ `openai-responses-shared.js`)

Each SSE frame is:
```text
event: {event_type}
data: {JSON payload with "type": event_type and monotonic "sequence_number": 0, 1, 2, ...}

```

Exact event lifecycle:
1. `response.created` (`{ response: { id: "resp_<24hex>", object: "response", created_at, status: "in_progress", model, previous_response_id, output: [], usage: null } }`)
2. `response.in_progress` (same `response`)
3. For reasoning (`<think>...</think>`):
   - `response.output_item.added` (`item: { id: "rs_<24hex>", type: "reasoning", status: "in_progress", summary: [] }`)
   - `response.reasoning_summary_part.added` (`summary_index: 0`, `part: { type: "summary_text", text: "" }`)
   - `response.reasoning_summary_text.delta` (`delta: "<chunk>"`) — streamed token-by-token
   - `response.reasoning_summary_text.done` (`text: "<full>"`)
   - `response.reasoning_summary_part.done` (`part: { type: "summary_text", text: "<full>" }`)
   - `response.output_item.done` (`item: { id, type: "reasoning", status: "completed", summary: [part] }`)
4. For visible assistant text:
   - `response.output_item.added` (`item: { id: "msg_<24hex>", type: "message", status: "in_progress", role: "assistant", content: [] }`)
   - `response.content_part.added` (`content_index: 0`, `part: { type: "output_text", text: "", annotations: [] }`)
   - `response.output_text.delta` (`delta: "<chunk>"`) — streamed token-by-token
   - `response.output_text.done` (`text: "<full>"`)
   - `response.content_part.done` (`part: { type: "output_text", text: "<full>", annotations: [] }`)
   - `response.output_item.done` (`item: { id, type: "message", status: "completed", role: "assistant", content: [part] }`)
5. For each tool call (`<tool_call>...</tool_call>`):
   - `response.output_item.added` (`item: { id: "fc_<24hex>", type: "function_call", status: "in_progress", call_id: "call_<24hex>", name, arguments: "" }`)
   - `response.function_call_arguments.delta` (`item_id: fc_id`, `output_index`, `delta: arguments_json`)
   - `response.function_call_arguments.done` (`item_id: fc_id`, `output_index`, `name`, `arguments: arguments_json`)
   - `response.output_item.done` (`item: { id: fc_id, type: "function_call", status: "completed", call_id, name, arguments: arguments_json }`)
6. Terminal event: `response.completed` (when `status === "completed"`) or `response.incomplete` (when `status === "incomplete"` with `incomplete_details: { reason: "max_output_tokens" | "cancelled" | "oom_kv_pages" }`), containing:
   - `output`: array of completed output items
   - `usage`: `{ input_tokens, input_tokens_details: { cached_tokens }, output_tokens, output_tokens_details: { reasoning_tokens }, total_tokens }`
     *(Note: `input_tokens` INCLUDES `cached_tokens`, matching OpenAI convention!)*
   - `metadata`: `{ branch_id, slot_pos, prefill_ms, prefill_tps, decode_ms, decode_tps }`

### 4.4 Qwen4 Native Token Framing (`qwen4_format.py`)

For full prompt (`parent === None`), **all data text is tokenized with `allow_special=false`** (anti-injection); only structural delimiters use special token IDs:

1. Mandatory header system block:
   ```text
   <|im_start|>system
   Reasoning effort is set to {effort}.

   # Tools

   You may call one or more functions to assist with the user query.

   You are provided with function signatures within <tools></tools> XML tags:
   <tools>
   {"type": "function", "function": {...}}
   </tools>

   If you choose to call a function, use exactly this format:
   <tool_call>
   <function={function-name}>
   <parameter={parameter-name}>
   {parameter-value}
   </parameter>
   </function>
   </tool_call><|im_end|>
   ```
   *(If `tools` is empty/absent, only `Reasoning effort is set to {effort}.` is inside this block.)*
2. Optional `instructions` system block (if top-level `instructions` was supplied):
   `<|im_start|>system\n{instructions}<|im_end|>\n`
3. Turns from `input`:
   - `system`/`developer` or `user`: `<|im_start|>{role}\n{content}<|im_end|>\n` (images encoded as `[id_vision_start, id_image_pad, id_vision_end]`)
   - `tool` (`function_call_output`): `<|im_start|>tool\n{content}\n<|im_end|>\n` *(note trailing `\n` before `<|im_end|>`!)*
   - `assistant` (replayed): `<|im_start|>assistant\n<think>{reasoning}</think>{text}{tool_calls}<|im_end|>\n` where each tool call is `<tool_call>\n<function={name}>\n<parameter={k}>\n{v}\n</parameter>\n</function>\n</tool_call>`
4. Generation prompt:
   - If `effort != "off"`: `<|im_start|>assistant\n<think>`
   - If `effort == "off"`: `<|im_start|>assistant\n<think></think>`

For delta prompt (`parent !== None`):
- If `!prev_ended_with_im_end`, emit `id_im_end`.
- Emit `encode_data("\n")`, then encoded delta turns, then generation prompt.

---

## 5. Interactive Write-Confirmation Gate (`confirm-writes.ts`)

Source: `/HARNESS/pi_extension/confirm-writes.ts`.

- **Bypass env var:** If `QWEN4_ALLOW_UNCONFIRMED_WRITES === "1"`, allow all tool calls without prompting.
- **Auto-approved read-only set:** `READ_ONLY_TOOLS = { "read", "grep", "find", "ls" }`. Any tool in this set runs immediately with no prompt.
- **Every other tool** (`write`, `edit`, `bash`, and any custom/MCP tool) requires interactive approval BEFORE execution:
  - **Fail-closed when non-interactive (no UI / headless / print mode):**
    Block execution and return tool error result:
    `Blocked {toolName}: interactive confirmation required (no UI available).`
  - **Interactive confirmation modal (`title`, `message`):**
    Helper `truncate(s, maxLen)`: if `s.length <= maxLen` return `s`, else `${s.slice(0, maxLen)}… (${s.length - maxLen} more chars)`.
    - **`write`:**
      - `title`: `Approve write: {path || "(unknown path)"}`
      - `message`: `Write {lines} lines ({bytes} bytes) to {path || "(unknown path)"}?`
        *(where `lines = content ? content.split("\n").length : 0`, `bytes = utf8ByteLen(content)`)*
    - **`edit`:**
      - `title`: `Approve edit: {path || "(unknown path)"}`
      - `message`: `Apply edit to {path || "(unknown path)"}?` + (when `oldText`/`old_string` or `newText`/`new_string` is present; note: for `edits[]` array, `chardx` should also render a preview of `edits[0]` or all `edits[]`!):
        ```text

        --- old ---
        {truncate(oldTxt, 240)}
        +++ new +++
        {truncate(newTxt, 240)}
        ```
    - **`bash`:**
      - `title`: `Approve bash command`
      - `message`:
        ```text
        Run shell command?

        $ {truncate(cmd, 600)}
        ```
    - **Any other tool:**
      - `title`: `Approve tool: {toolName}`
      - `message`:
        ```text
        Allow {toolName} with arguments:
        {truncate(JSON.stringify(input ?? {}, null, 2), 500)}
        ```
  - **If user denies:** Block execution and return tool error result:
    `User denied {toolName} execution.`

---

## 6. Session, Compaction, Input Expansion & Slash-Command Conventions

### 6.1 Compaction & Branch Summarization (`compaction.js`, `branch-summarization.js`, `compaction/utils.js`, `messages.js`)

**Default compaction settings (`SETTINGS_DEFAULTS.compaction`):**
- `enabled`: `true`
- `reserveTokens`: `16384`
- `keepRecentTokens`: `20000`
- Auto-compaction threshold check (`shouldCompact`): `contextTokens > contextWindow - reserveTokens`
  *(Note: on 32768-token Qwen4, `32768 - 16384 = 16384` tokens triggers threshold auto-compaction unless overridden in settings.)*
- Token estimation heuristic when provider usage isn't available: `Math.ceil(chars / 4)` (`4800` chars per image).
- Cut-point selection (`findCutPoint`): walks backwards from newest message accumulating `estimateTokens` until `>= keepRecentTokens`; may cut at `user`, `assistant`, `bashExecution`, `custom`, `branchSummary`, or `compactionSummary`, **NEVER** at `toolResult` (so tool calls stay paired with their results).

**Exact compaction summarization system prompt (`SUMMARIZATION_SYSTEM_PROMPT`):**
```text
You are a context summarization assistant. Your task is to read a conversation between a user and an AI assistant, then produce a structured summary following the exact format specified.

Do NOT continue the conversation. Do NOT respond to any questions in the conversation. ONLY output the structured summary.
```

**Exact conversation serialization (`serializeConversation`):**
- Skips thinking blocks. Joins parts with `"\n\n"`:
  - User: `[User]: {text}`
  - Assistant text: `[Assistant]: {text}`
  - Assistant tool calls: `[Assistant tool calls]: {name}({k}={JSON.stringify(v)}, ...); ...`
  - Tool result: `[Tool result]: {text}` (truncated at **2000 chars** with `\n\n[... {truncatedChars} more characters truncated]`)

**Exact initial compaction user prompt:**
```text
<conversation>
{conversationText}
</conversation>

The messages above are a conversation to summarize. Create a structured context checkpoint summary that another LLM will use to continue the work.

Use this EXACT format:

## Goal
[What is the user trying to accomplish? Can be multiple items if the session covers different tasks.]

## Constraints & Preferences
- [Any constraints, preferences, or requirements mentioned by user]
- [Or "(none)" if none were mentioned]

## Progress
### Done
- [x] [Completed tasks/changes]

### In Progress
- [ ] [Current work]

### Blocked
- [Issues preventing progress, if any]

## Key Decisions
- **[Decision]**: [Brief rationale]

## Next Steps
1. [Ordered list of what should happen next]

## Critical Context
- [Any data, examples, or references needed to continue]
- [Or "(none)" if not applicable]

Keep each section concise. Preserve exact file paths, function names, and error messages.
```
*(If `/compact <instructions>` was given, appends `\n\nAdditional focus: {customInstructions}`. If a previous compaction exists, `<previous-summary>\n{previousSummary}\n</previous-summary>\n\n` precedes the update prompt.)*

**Exact file tracking tags appended to summary (`formatFileOperations`):**
Tracks `path` arguments from `read`, `write`, `edit` calls (`readFiles` excludes any file also modified; both sorted alphabetically):
```text

<read-files>
path/a
</read-files>

<modified-files>
path/b
</modified-files>
```

**Exact model-visible wrapper when replaying a compaction or branch summary (`messages.js`):**
Both are converted to a `role: "user"` message!
- Compaction summary:
  ```text
  The conversation history before this point was compacted into the following summary:

  <summary>
  {summary}
  </summary>
  ```
- Branch summary:
  ```text
  The following is a summary of a branch that this conversation came back from:

  <summary>
  {summary}</summary>
  ```
- **Statefulness reset:** Because a compaction entry resets the conversation prefix, `qwen4-stateful.ts` stops searching for `previous_response_id` at any `compaction` or `branch_summary` boundary, causing the next request to send a fresh full `input` (rebuilding KV/GDN from the compacted history).

### 6.2 User Input Transformations (Model-Visible)

1. **`!<command>` (user shell command included in context) & `!!<command>` (excluded from context):**
   - Output is ANSI-stripped, binary-sanitized (`[\x00-\x08\x0B\x0C\x0E-\x1F\uFFF9-\uFFFB]` removed), `\r` removed, tail-truncated to 2000 lines / 50KB (full output saved to `pi-bash-*.log` on truncation).
   - For `!<command>` (not `!!`), converted to a `role: "user"` message (`bashExecutionToText`):
     ````text
     Ran `{command}`
     ```
     {output}
     ```
     ````
     (or `Ran \`{command}\`\n(no output)` if empty), followed optionally by:
     - `\n\n(command cancelled)` if cancelled
     - `\n\nCommand exited with code {exitCode}` if non-zero exit code
     - `\n\n[Output truncated. Full output: {fullOutputPath}]` (or `[Output truncated. Could not save the full output: {err}]` or `[Output truncated]`) if truncated.
2. **`/skill:<name> [args]` expansion (`agent-session.js`):**
   Expands into the user message text:
   ```text
   <skill name="{skill.name}" location="{skill.filePath}">
   References are relative to {skill.baseDir}.

   {bodyWithoutFrontmatter}
   </skill>
   ```
   (followed by `\n\n{args}` if `args` is non-empty).
3. **`@<file>` CLI/input file attachment (`file-processor.js`):**
   - Text file: `<file name="{absolutePath}">\n{content}\n</file>\n`
   - Image file: `<file name="{absolutePath}">{hints.join("\n")}</file>\n` + image attachment block.

### 6.3 Slash Commands (`slash-commands.js` + `qwen4-stateful.ts`)

**Extension commands added by `qwen4-stateful.ts` (essential for `chardx`):**
- `/load` — Load local Qwen4 weights into RAM (with `/proc/meminfo` pre-flight check + interactive 507 popup). On success notifies: `Qwen4 weights loaded and ready.`
- `/unload` — Unload local Qwen4 weights from RAM immediately (`POST /v1/engine/unload`, stops heartbeat, clears lease). Notifies: `Qwen4 weights unloaded (RAM freed).` or `Qwen4 weights were already unloaded.`

**Core `pi` built-in slash commands (`BUILTIN_SLASH_COMMANDS`):**
- `/new` — Start a new session (resets conversation & `previous_response_id`; shows `✓ New session started`).
- `/compact [instructions]` — Manually compact session context (aborts any active run, runs summarization, records compaction checkpoint, resets `previous_response_id`).
- `/model [provider/model]` — Select model / open model selector UI.
- `/thinking [level]` — Set thinking/reasoning level (`off`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`; shows `Thinking level: {level}` or error `Unknown thinking level "{arg}". Available levels: ...`).
- `/session` — Show current session info and token/cost stats.
- `/name [name]` — Set or display session name.
- `/tree` — Navigate session tree (switch branches).
- `/fork` — Fork a new session from a previous user message.
- `/clone` — Duplicate current session at current position.
- `/resume` — Resume another saved session.
- `/copy` — Copy last assistant message to clipboard.
- `/export [path]` — Export session (HTML or JSONL).
- `/import <path>` — Import JSONL session.
- `/reload` — Reload config, extensions, skills, prompt templates, and `AGENTS.md`/`CLAUDE.md` context files.
- `/settings`, `/hotkeys`, `/scoped-models`, `/trust`, `/login`, `/logout`, `/share`, `/bug`, `/changelog`, `/quit` (exit & release lease cleanly).

### 6.4 Lease Lifecycle & HTTP 507 Low-RAM Modal (`qwen4-stateful.ts` + `manager.py` + `server.py`)

**Client lease defaults & env vars:**
- `client_id`: `pi-{uuid}` (for `chardx`, e.g. `chardx-{uuid}`).
- `QWEN4_LEASE_ENABLED`: `"0"` disables lease acquisition; enabled by default.
- `QWEN4_LEASE_TTL_S`: `60` s (server clamps to `[5.0, 3600.0]`).
- `QWEN4_HEARTBEAT_MS`: `20000` ms (20 s interval).
- `QWEN4_LOAD_TIMEOUT_MS`: `180000` ms (180 s).
- Server grace period after last lease closes: `--lease-grace` default `15.0` s.
- Server RAM headroom default: `--ram-headroom-mib` default `1536` MiB.

**Lifecycle hooks:**
1. **Session start** (when active provider is `qwen4`) & **`/load`** & **switching to `qwen4` (`/model`)**:
   - Deduplicate concurrent loads via single in-flight promise.
   - Show status `"Loading Qwen4 weights..."`.
   - `POST /v1/engine/leases` with `{ "client_id": id, "ttl_s": 60, "load": true, "force": false }` (timeout 180 s).
   - On HTTP 200 with `loaded !== false`: mark lease held, start 20 s heartbeat timer.
2. **Heartbeat (every 20 s while lease held):**
   - `POST /v1/engine/leases` with `{ "client_id": id, "ttl_s": 60, "load": false }` (timeout 3 s).
   - If response has `loaded === false` (engine was manually or idle unloaded elsewhere): mark lease not held and stop heartbeating until next prompt or `/load` (do NOT silently reload!).
3. **Before every `/v1/responses` request:**
   - Ensure engine is loaded (if user cancelled at startup or ran `/unload`, prompts again; if still cancelled, throws `"Qwen4 model load cancelled (insufficient RAM)."`).
4. **Session exit (`/quit`, `Ctrl+C`/`SIGINT`/`SIGTERM`) or switching away from `qwen4`:**
   - Stop heartbeat, mark lease released, send `DELETE /v1/engine/leases/{encodeURIComponent(client_id)}` (timeout 2 s) so server flushes KV/GDN and unloads weights after the grace period when the last client closes.

**HTTP 507 `insufficient_memory` response shape (`manager.py` / `responses_api.py`):**
```json
{
  "error": {
    "message": "Insufficient available RAM to load model: need 18432 MiB (16896 MiB model + 1536 MiB headroom), 12000 MiB available (short by 6432 MiB).",
    "type": "server_error",
    "code": "insufficient_memory",
    "details": {
      "mem_total_mib": 27699,
      "mem_available_mib": 12000,
      "swap_free_mib": 0,
      "required_mib": 16896,
      "headroom_mib": 1536,
      "threshold_mib": 18432,
      "shortfall_mib": 6432,
      "ok": false
    }
  }
}
```

**Exact interactive 507 popup (`qwen4-stateful.ts` lines 227–272):**
- Format helper: `fmtGib(mib) = (mib / 1024).toFixed(1)` (or `"?"` if non-finite).
- **Modal title:**
  `Insufficient RAM to load Qwen4 ({avail} GiB free / {need} GiB needed — free ~{shortfall} GiB)`
- **Detail line:**
  `Need {need} GiB ({model} GiB model + {headroom} GiB headroom); {avail} GiB available.`
- **Interactive select choices (exact labels):**
  1. `Retry` → loops and retries `POST /v1/engine/leases` with `force: false`.
  2. `Load anyway (ignore RAM check)` → loops and retries `POST /v1/engine/leases` with `force: true`.
  3. `Cancel` (or Esc) → notifies warning `"Qwen4 not loaded. Free RAM and run /load or send a message to retry."` and returns `false`.
- **Non-interactive fallback:** On startup returns `false`; on active prompt throws `errObj.message || detailLine`.
