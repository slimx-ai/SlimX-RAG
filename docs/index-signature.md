# Index compatibility signature

SlimX-RAG 0.2.7 introduces an additive `index_signature` contract for downstream
applications that need to know whether a previously indexed document still belongs to the
active, compatible corpus.

The signature is returned by:

- `GET /ready` (including structured not-ready responses when a partial signature is knowable)
- `GET /api/config`
- `POST /api/index`
- `POST /api/index/file`
- `POST /api/admin/embedding`
- `POST /api/admin/index/reset` (added in 0.2.8)

All pre-0.2.7 response fields remain unchanged.

## Contract

`IndexSignature` is an immutable engine DTO. Its wire form contains:

- `signature_version`, `engine`, and informational `engine_version`
- `signature_complete` (`false` means configured/partial, never a build claim)
- persistent, opaque `index_instance_id`
- `vector_backend`, backend-namespace version, and a sanitized corpus namespace
- index-shaping version/fingerprint and the normalized metadata whitelist
- effective embedding provider, model, dimension, resolved runtime identity, configuration
  version, and fingerprint
- parser-registry version and fingerprint (ordered parser names/versions plus effective
  extraction backend identity)
- `chunk_config_version` for the shared chunk-ID envelope, the combined
  `chunk_config_fingerprint`, and separate `text_chunk_config_fingerprint`,
  `file_chunk_config_version`, and `file_chunk_config_fingerprint`
- the file pipeline's effective token cap and versioned counter/tokenizer identity
- document/content identity protocol versions and persisted index-state schema version
- one canonical `compatibility_fingerprint`

The text fingerprint uses the same size, overlap, and ordered separators used by the
recursive character chunker. The file fingerprint uses the exact structured chunk-ID
formula used by the token/structure-aware chunker. Keeping those formulas in the hashing
layer prevents the receipt from drifting from real chunk identities.

`chunk_config_version="chunk-v1"` identifies the shared chunk-ID envelope made from
parent identity, content hash, configuration fingerprint, and ordinal. The structured
file configuration preimage has its own
`file_chunk_config_version="structured-v2"`. Version 2 adds the effective token cap and
counter/tokenizer identity to the earlier structured-v1 preimage, so indexes built with
the pre-0.2.7 formula intentionally receive different file fingerprints and chunk IDs.
They require a rebuild rather than being described as another structured-v1 corpus.

`index_instance_id` is stored in `index_instance_id` on the index output volume. It survives
ordinary service restarts and document additions. A new index volume, or the embedding
admin reset that deliberately discards the corpus, creates a new identity even when every
configuration value is otherwise identical. First-use creation uses an exclusive lock and
atomic publish, so concurrent workers converge on one persisted identity. The lock retains
an advisory owner lock for its full critical section and safely recovers an abandoned stale
owner file after a crash.

The CLI and HTTP service both derive identity and receipt paths from `index_path.parent`;
placing `index_state.json` on a separate directory or volume does not split the lifecycle.

Every successful CLI or HTTP build also atomically writes `index_build_receipt.json` beside
the identity. The receipt contains the complete canonical signature and document pipeline;
its own fingerprint binds both. CLI `--reindex` rotates the instance ID and writes a receipt
for the replacement build. It clears the prior tracked corpus before upserting, so changed
chunk IDs or embedding dimensions cannot leave vectors from two signatures in one index.
This verified CLI reset is limited to local JSONL and FAISS. Qdrant/pgvector `--reindex`
fails before touching identity, receipt, state, or the remote namespace until those
backends provide a verified full-namespace reset primitive.

## Compatibility semantics

Consumers should persist the `index_signature` returned by a successful index operation
and compare its `compatibility_fingerprint` with the current successful `/ready` response.
A different fingerprint means the document must be reindexed. A missing signature from an
older server or document record is unknown compatibility and should also be treated as
needing reindex, not as compatible.

DOCX parser v3 reads visible paragraph, cell and footnote runs through hyperlinks and
content controls, including inherited paragraph and character `w:vanish` formatting.
It skips deleted revisions and nested text boxes. This is text extraction, not a
redaction guarantee or a Word layout renderer. The parser registry fingerprint changes for every corpus,
including those without DOCX files. Drain writes and rebuild on a separate volume
from current, authorized originals before switching. Keep the prior engine and
paired volume for rollback. Reconcile all intervening deletions before reactivation.

The compatibility fingerprint includes the persistent instance ID, backend, all
vector-affecting embedding inputs, parser registry, both chunk profiles, sanitized corpus
namespace, metadata shaping, and identity/index schema versions. It deliberately excludes
package patch version and operational settings such as top-k, retrieval candidate counts,
device, batching, retries, auth, LLM settings, paths, and timestamps.
Compatibility-changing implementation work must bump the relevant explicit
config/protocol version.

For the deterministic hash provider, the effective model is `hash-blake2b-v1`; inactive
OpenAI/Hugging Face model settings do not affect its fingerprint. Index receipts use the
canonical dimension evidence order: emitted vector length, loaded backend dimension,
persisted `actual_dim`, then configured fallback. The same resolver is used by HTTP text/file
indexing, readiness/config inspection, and CLI indexing. Persisted `actual_dim` is written
only when emitted/backend evidence exists; a configured fallback is never relabeled actual.

Structured file signatures use the same effective cap as real chunking:
`max(8, min(configured_max_tokens, counter.max_tokens))`. The cap, counter name, counter
protocol version, and tokenizer identity all participate in the real chunk ID and public
fingerprint. Changing a tokenizer/counter contract therefore cannot silently reuse old
structured chunk identities.

For Hugging Face embeddings, a complete signature requires the loaded model's resolved
commit and also binds the tokenizer revision, class, and vocabulary fingerprint. An
unpinned model is therefore never represented by a generic `@unpinned` token or a mutable
configured label such as `main`. PDF extraction binds the effective `pypdf`
availability/version; DOCX binds either the installed `python-docx` version or the built-in
`zip-xml-v1` fallback. Dependency changes cannot silently reuse a receipt built through
another extraction path.

If SentenceTransformers cannot expose runtime commit metadata, an explicitly configured
40- or 64-hex commit digest is accepted as immutable provenance. Mutable labels (including
`main`) and local model paths without a resolved commit/content identity fail closed rather
than producing a complete receipt.

An empty/unbuilt `GET /api/config` response is explicitly `configured_partial` and has
`signature_complete=false`. Config inspection reads only settings, local state, identity,
and the persisted receipt: it does not initialize/download an embedder or contact a remote
index. Once a build receipt exists, `/api/config` returns that persisted build signature as
authoritative and includes the current configured partial signature separately. `/ready`
performs the deep runtime comparison and reports a mismatch instead of reconstructing the
old corpus identity from today's environment.

## Document pipeline receipts

Successful indexing responses also include `document_pipeline`:

- `/api/index` (0.3.0): `ingest_mode="text"`, structured-token chunker, `source_type="text"`,
  `parser={"name": "native-text", "version": ...}`; its `chunk_config_fingerprint` is the
  `file_chunk_config_fingerprint`. Releases before 0.3.0 reported the recursive-character chunker
  with `parser=null` and the `text_chunk_config_fingerprint`.
- `/api/index/file`: `ingest_mode="file"`, structured-token chunker, actual source type,
  parser name/version, and extraction backend/version.
  With multipart `include_reader_text=true`, successful DOCX indexing also returns the visible
  paragraphs and referenced footnotes in `reader_text` unless they exceed `RAG_MAX_TEXT_CHARS` or 4 MiB UTF-8.

The receipt identifies which chunk fingerprint applies to that document. `index_shaping_version`
is `index-shaping-v7`. HTTP text and file uploads now derive parent and chunk IDs from the
workspace-scoped document hash. Earlier builds could overwrite identical passages when two
workspaces reused a document ID. Rebuild from authorized sources on a fresh volume, preserve
the deletion ledger and refresh stored chunk references before switching. Copying an old
index or changing its receipt cannot recover displaced passages. Posted text is parsed and chunked by the structured pipeline
(every chunk carries parent identity, `page_type`, `section` and `display_text` and embeds the
identity prefix), heading-only parents emit no chunk, and a heading-less fact sheet that fits the
budget is addressed by its fields (one unit per labelled field plus one for the remaining
elements, each displaying the whole sheet, sharing one parent and cited by its label), every unit of
such a sheet shares one parent, and the identity prefix keeps the document's own title beside a
caller title (a filename title's words feed only exact-identifier matching), and a source-code
document's chunks carry a `Language: <language>` identity line and a `language` metadata key
(parser-inferred from the file extension), so indexes shaped by v1 to v4 report
`index_signature_mismatch` and must be rebuilt.

## Local HTTP document publication

For local JSONL, one corpus lease covers document replacement or deletion, state
bookkeeping and any receipt update. The receipt describes compatibility and the last
build pipeline. It cannot certify a particular document revision. Deletion leaves
the receipt unchanged.

Before mutation the service pins the previous JSONL, state and receipt in
`.slimx-publication/` beside the index using hard links where possible and copies
otherwise. The atomic `.slimx-publication.json` marker records the instance, paths,
parent identities (resolved path, inode and filesystem ID where available) and which
files existed. Removing it commits the operation. A lost response can follow
a successful commit. Inspect the document or repeat the same request to reconcile.

On POSIX filesystems, the service flushes undo files and the marker before mutation,
then flushes changed files, deletion records and directories before acknowledging
commit. Keep the original paths and regular files. Do not redirect recovery artifacts
with symlinks. The filesystem and storage device must honor file and directory fsync.
Precreate parent directories on their intended mounts. First-use creation does not
flush the entire chain of ancestor directories. This ordering does not establish
hardware power-loss safety. For HTTP 503
`index_storage_full`, restore free blocks, inodes or quota and retry. Keep the ledger.

After an interruption the next service corpus access, including `/ready`, restores the
previous files before use. If restoration fails, access returns 503 with
`index_publication_incomplete`. Preserve both recovery artifacts, restore the original
mounts, paths, permissions and free space, then retry `/ready`. Config inspection and
standalone loaders cannot perform recovery. Drain writers and complete recovery
before switching tools or upgrading. A relocated or replaced directory, changed
filesystem identity or legacy marker without parent identities blocks recovery.
For a legacy marker, finish recovery on the originating engine before upgrading.

A successful local JSONL DELETE returns `deletion_fenced: true`, the workspace and
document IDs and a nonnegative chunk count. Even zero chunks retires the identity.
An empty file named by the existing path digest in `.slimx-deleted/` participates in
the same commit. On reload, a malformed ledger or a retired ID in state or chunks
blocks service. Restore all files together. This cannot detect a deletion omitted from
both the ledger and the snapshot. Live replacement remains supported. Both ingest endpoints return
terminal 409 `document_deleted` for retired IDs. Use a new document ID to recreate.

Keep that directory with the index volume across restarts, resets and CLI rebuilds.
There is no expiry. Discard it only when permanently retiring the namespace and
excluding all old clients, requests and retries. The first deletion adds a format
line to the on-disk instance file without rotating the public generation. Pre-upgrade
writers reject that format. Drain all old writers before upgrading and never mix
versions, strip the line or downgrade a fenced volume. Only local JSONL has the
transactional acknowledgement. Direct backend writers bypass this service contract.

A local query crossing a generation or embedding change returns retryable 409
`index_generation_changed_retry`. Repeat it against the current configuration.

## Reset behavior

On local JSONL and FAISS, `POST /api/admin/embedding` refuses device-only or repeated
settings on an existing corpus (409 `embedding_space_unchanged`). Check `/ready` for
`embedding_reset_cas: true` and the active HF commit (`hf_revision`). Send the observed
`expected_index_instance_id` (null for no instance) to reject a race under the write lock
(409 `index_generation_changed`). After model and tokenizer preflight, one transaction
replaces the corpus, identity, receipt, override and state. Failed rollback invalidates
the identity and receipt and reports `index_reset_partial_failure`.

Qdrant and pgvector currently have no host-level truncate primitive, so the endpoint returns
HTTP 409 before changing the embedding override, corpus metadata, or instance identity.
Operators must reset those remote corpus namespaces explicitly and then reconfigure/reindex.

### Explicit same-embedding maintenance reset (0.2.8)

`POST /api/admin/index/reset` is the recovery contract for a global signature, receipt,
state, or instance mismatch when changing embedding settings would be false provenance.
It is intentionally narrower than a generic deletion API:

- canonical `RAG_AUTH_TOKEN` must be configured and supplied as a Bearer token;
- `confirmation` must be the exact literal `RESET INDEX`;
- `expected_index_instance_id` is required but nullable (`null` asserts that no identity
  exists), and is always compared under the corpus lease;
- `expected_compatibility_fingerprint` is also required but nullable. Null is accepted only
  when the receipt is unreadable or belongs to a different instance; otherwise it must match
  the authoritative receipt or one of the engine's configured/runtime partial signatures;
- no request field selects a path, collection, namespace, document, or arbitrary artifact.

The endpoint preflights the active embedder and token counter, then reuses the transactional
local/FAISS reset with the current embedding settings while leaving `embed_override.json`
absent or byte-for-byte unchanged. Its response contains `previous_index_instance_id`,
`previous_index_signature` and source, `new_index_instance_id`, the new incomplete
`index_signature` and source, top-level `engine_version`, and `index_reset=true`.

HTTP 409 precondition/configuration failures are structured and do not mutate artifacts.
Qdrant/pgvector return `index_reset_backend_unsupported` plus an `owner_action` before any
preflight or mutation. A failed local transaction rolls all staged corpus artifacts back;
if rollback cannot be proven, the existing partial-failure contract invalidates identity and
receipt rather than claiming the previous corpus is usable.

Every indexing request snapshots the instance generation and signature-shaping settings
before off-lock parse/chunk/embed work, then compares them under the final write lease. Work
that crossed a reset returns structured `index_generation_changed_retry`; concurrent first
writers cannot both publish into the initial generation.

`/ready` is the recovery diagnostic surface. Every ready/not-ready response includes
`auth_enabled` and top-level `engine_version`; invalid receipts and state use the distinct
reasons `index_build_receipt_invalid` and `index_state_invalid`. For a receipt-instance
mismatch it also returns `active_index_signature`, built with the observed active instance,
so the caller can satisfy instance CAS without trusting the foreign receipt. `/api/config`
remains offline; an unreadable state may still make config inspection fail, so recovery
clients should use `/ready` and may send a null fingerprint only when no trustworthy
signature is available.

## Security

The contract never serializes raw `backend_config`, URLs, connection strings, API keys,
tokens, passwords, index/storage paths, or embedding device selection. The sanitized
namespace includes the non-secret remote corpus coordinates needed to avoid false matches:
Qdrant host/port + collection, or PostgreSQL host/port + database + schema/table. An explicit
`corpus_namespace` can replace those derived coordinates. Credential and connection-option
rotation remains compatibility-neutral; changing the remote cluster/database, collection,
schema/table, backend type, metadata shaping, or persistent instance changes compatibility.
