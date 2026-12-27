import {
	CLIENT_CAPABILITIES_META_KEY,
	type CallToolResult,
	type InputRequiredResult,
	inputRequired,
	inputResponse,
	type ServerContext,
} from "@modelcontextprotocol/server"
import { z } from "zod"
import { optionalNamespaceSchema } from "../namespace"
import { DESTRUCTIVE_MEMORY_TOOL_ANNOTATIONS } from "./annotations"
import {
	legacyNamespaceInput,
	namespaceArg,
	withLegacyNamespace,
} from "./compat"
import { forgetMemoryOutputSchema } from "./output-schemas"
import { textContent, type ToolDeps } from "./types"

const MAX_IDS = 100
const CANDIDATE_LIMIT = 5
const CONFIRM_KEY = "confirm_forget"

type ForgetArgs = {
	ids?: string[]
	content?: string
	confirm?: boolean
	namespace?: string
	containerTag?: string
}

type Pending = { id: string; memory: string }

type ForgetStatus =
	| "forgotten"
	| "confirmation_required"
	| "cancelled"
	| "not_found"
	| "candidates"

function forgetResult(
	namespace: string,
	success: boolean,
	status: ForgetStatus,
	message: string,
	extra: Record<string, unknown> = {},
): CallToolResult {
	return {
		content: [textContent(message)],
		structuredContent: withLegacyNamespace({
			action: "forget" as const,
			success,
			namespace,
			message,
			status,
			...extra,
		}),
	}
}

// Only 2026-era requests carry capabilities per request; stateless legacy requests never saw initialize, so they use the confirm flag instead.
function canElicit(context: ServerContext | undefined): boolean {
	const envelope = context?.mcpReq?.envelope
	if (!envelope) return false
	const capabilities = Reflect.get(envelope, CLIENT_CAPABILITIES_META_KEY)
	return Boolean(
		capabilities &&
			typeof capabilities === "object" &&
			Reflect.get(capabilities, "elicitation"),
	)
}

// The echoed requestState is only compared with the server-derived key, so a tampered value can just trigger a re-ask.
function userAnswer(
	context: ServerContext | undefined,
	key: string,
): "accepted" | "declined" | "unanswered" {
	const answer = inputResponse(context?.mcpReq.inputResponses, CONFIRM_KEY)
	if (answer.kind !== "elicit" || context?.mcpReq.requestState?.() !== key) {
		return "unanswered"
	}
	return answer.action === "accept" && answer.content?.confirm === true
		? "accepted"
		: "declined"
}

const describePending = (pending: Pending[]) =>
	pending.map((m) => `- ${m.id}: "${m.memory}"`)

function askToConfirm(
	pending: Pending[],
	namespace: string,
	key: string,
): InputRequiredResult {
	const what =
		pending.length === 1 ? "this memory" : `these ${pending.length} memories`
	return inputRequired({
		inputRequests: {
			[CONFIRM_KEY]: inputRequired.elicit({
				message: [
					`Forget ${what} from "${namespace}"?`,
					"",
					...describePending(pending),
				].join("\n"),
				requestedSchema: {
					type: "object",
					properties: {
						confirm: { type: "boolean", title: `Yes, forget ${what}` },
					},
					required: ["confirm"],
				},
			}),
		},
		requestState: key,
	})
}

function confirmationRequired(
	namespace: string,
	pending: Pending[],
	errors: { id: string; error: string }[] = [],
) {
	const ids = JSON.stringify(pending.map((m) => m.id))
	return forgetResult(
		namespace,
		false,
		"confirmation_required",
		[
			"Nothing was forgotten yet. Show the user these memories and ask whether to forget them:",
			...describePending(pending),
			`Only if they say yes, call forget_memory again with ids ${ids} and confirm: true.`,
		].join("\n"),
		errors.length > 0 ? { pending, errors } : { pending },
	)
}

const cancelled = (namespace: string) =>
	forgetResult(
		namespace,
		false,
		"cancelled",
		"The user chose to keep these memories. Nothing was forgotten.",
	)

async function forgetIds(deps: ToolDeps, namespace: string, ids: string[]) {
	const result = await deps.getClient(namespace).forgetByIds(ids)
	const lines = result.forgotten.map((m) => `- ${m.id}: "${m.memory}"`)
	for (const e of result.errors)
		lines.push(`- ${e.id}: not forgotten (${e.error})`)
	const count = result.forgotten.length
	const head =
		count > 0
			? `Forgot ${count} memor${count === 1 ? "y" : "ies"}.`
			: "No memories were forgotten."
	return forgetResult(
		result.namespace,
		count > 0,
		count > 0 ? "forgotten" : "not_found",
		[head, ...lines].join("\n"),
		{
			id: result.forgotten[0]?.id,
			forgotten: result.forgotten,
			errors: result.errors,
		},
	)
}

async function forgetByIdsWithConsent(
	deps: ToolDeps,
	namespace: string,
	ids: string[],
	args: ForgetArgs,
	context: ServerContext | undefined,
) {
	const elicit = canElicit(context)
	const key = ids.join(",")
	if (elicit) {
		const answer = userAnswer(context, key)
		if (answer === "accepted") return forgetIds(deps, namespace, ids)
		if (answer === "declined") return cancelled(namespace)
	} else if (args.confirm === true) {
		return forgetIds(deps, namespace, ids)
	}

	// Look the memories up only to show them; an elicited answer or confirm skips this.
	const client = deps.getClient(namespace)
	const found = await Promise.all(ids.map((id) => client.getMemory(id)))
	const pending = found.filter((m): m is Pending => m !== null)
	const errors = ids
		.filter((_, i) => found[i] === null)
		.map((id) => ({ id, error: "not found" }))
	if (pending.length === 0) {
		return forgetResult(
			namespace,
			false,
			"not_found",
			"Nothing was forgotten. No memory exists with those IDs.",
			{ errors },
		)
	}
	if (elicit) return askToConfirm(pending, namespace, key)
	return confirmationRequired(namespace, pending, errors)
}

export async function forgetMemory(
	deps: ToolDeps,
	args: ForgetArgs,
	context?: ServerContext,
): Promise<CallToolResult | InputRequiredResult> {
	try {
		const namespace = await deps.resolveNamespace(namespaceArg(args))
		if (args.ids !== undefined) {
			const ids = [...new Set(args.ids.map((id) => id.trim()))]
			if (ids.length === 0 || ids.length > MAX_IDS || ids.some((id) => !id)) {
				throw new Error(`Pass between 1 and ${MAX_IDS} nonempty memory IDs.`)
			}
			return await forgetByIdsWithConsent(deps, namespace, ids, args, context)
		}

		const content = args.content
		if (!content?.trim()) {
			return forgetResult(
				namespace,
				false,
				"not_found",
				"Pass ids (from search_memory) to forget memories.",
			)
		}

		const { results } = await deps
			.getClient(namespace)
			.search(content, "memories", CANDIDATE_LIMIT)
		const candidates = results.map(({ id, text, similarity }) => ({
			id,
			text,
			similarity,
		}))
		const exact = candidates.find((c) => c.text === content)
		if (exact) {
			const pending = [{ id: exact.id, memory: exact.text }]
			if (!canElicit(context)) return confirmationRequired(namespace, pending)
			const answer = userAnswer(context, exact.id)
			if (answer === "accepted") {
				return await forgetIds(deps, namespace, [exact.id])
			}
			if (answer === "declined") return cancelled(namespace)
			return askToConfirm(pending, namespace, exact.id)
		}

		if (candidates.length === 0) {
			return forgetResult(
				namespace,
				false,
				"not_found",
				"Nothing was forgotten. No matching memory found.",
				{ candidates },
			)
		}
		const lines = candidates.map(
			(c) => `- ${c.id} [${(c.similarity * 100).toFixed(0)}%] ${c.text}`,
		)
		return forgetResult(
			namespace,
			false,
			"candidates",
			[
				"Nothing was forgotten yet. Closest memories:",
				...lines,
				"Call forget_memory again with the ids to forget.",
			].join("\n"),
			{ candidates },
		)
	} catch (error) {
		return deps.errorResult(error)
	}
}

export function register(deps: ToolDeps) {
	deps.server.registerTool(
		"forget_memory",
		{
			title: "Forget Memory",
			description:
				"Forget extracted memories, not source documents. Forgetting always needs the user's confirmation: clients that support elicitation show the user a confirmation prompt; otherwise the first call only returns the memories, and you must show them to the user and call again with their ids and confirm: true once they agree. Use memory IDs from search_memory or list_memories in the same space. Without an ID, pass content: an exact match among the closest memories is offered for confirmation; otherwise matching candidates are returned for review. Pass namespace to override the active space.",
			inputSchema: z.object({
				ids: z
					.array(z.string().trim().min(1))
					.min(1)
					.max(MAX_IDS)
					.optional()
					.describe(
						"Memory IDs from search_memory or list_memories, never document IDs",
					),
				content: z
					.string()
					.max(200000, "Content exceeds maximum length")
					.optional()
					.describe(
						"Text of the memory to forget. Used only when ids is not given.",
					),
				confirm: z
					.boolean()
					.optional()
					.describe(
						"Set to true only after the user explicitly agreed to forget the memories with these ids",
					),
				namespace: optionalNamespaceSchema,
				...legacyNamespaceInput,
			}),
			outputSchema: forgetMemoryOutputSchema,
			annotations: DESTRUCTIVE_MEMORY_TOOL_ANNOTATIONS,
		},
		async (args, context) => forgetMemory(deps, args, context),
	)
}
