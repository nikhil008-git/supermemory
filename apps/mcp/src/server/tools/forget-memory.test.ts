import {
	CLIENT_CAPABILITIES_META_KEY,
	isInputRequiredResult,
} from "@modelcontextprotocol/server"
import { describe, expect, it, vi } from "vitest"
import type { z } from "zod"
import * as forgetMemory from "./forget-memory"
import type { ToolDeps } from "./types"
import { errorResult } from "./types"

type Registered = {
	config: { outputSchema: z.ZodTypeAny }
	cb: (
		args: Record<string, unknown>,
		context: unknown,
	) => Promise<Record<string, unknown>>
}

const memories: Record<string, string> = {
	m1: "User lives in Pune",
	m2: "User prefers tea",
}

function fakeDeps() {
	const client = {
		getMemory: vi.fn(async (id: string) =>
			memories[id] ? { id, memory: memories[id] } : null,
		),
		search: vi.fn().mockResolvedValue({
			results: [{ id: "m1", text: "User lives in Pune", similarity: 0.93 }],
			passages: [],
			timing: 0,
		}),
		forgetByIds: vi.fn(async (ids: string[]) => ({
			forgotten: ids
				.filter((id) => memories[id])
				.map((id) => ({ id, memory: memories[id] })),
			errors: ids
				.filter((id) => !memories[id])
				.map((id) => ({ id, error: "not found" })),
			namespace: "active",
		})),
	}
	let tool: Registered | undefined
	const deps = {
		server: {
			registerTool: (_name: string, config: unknown, cb: unknown) => {
				tool = { config, cb } as Registered
			},
		},
		getClient: vi.fn(() => client),
		resolveNamespace: vi.fn(async (explicit?: string) => explicit ?? "active"),
		errorResult,
	} as unknown as ToolDeps
	forgetMemory.register(deps)
	return { forget: tool as Registered, client }
}

// A 2026-era client that declared elicitation, optionally answering a previous prompt.
function elicitingContext(
	answer?: Record<string, unknown>,
	requestState?: string,
) {
	return {
		mcpReq: {
			envelope: { [CLIENT_CAPABILITIES_META_KEY]: { elicitation: {} } },
			inputResponses: answer ? { confirm_forget: answer } : undefined,
			requestState: () => requestState,
		},
	}
}

const accept = { action: "accept", content: { confirm: true } }

describe("forget_memory without elicitation", () => {
	it("only previews the memories on the first call", async () => {
		const { forget, client } = fakeDeps()

		const result = await forget.cb({ ids: ["m1", "m2"] }, {})

		expect(client.forgetByIds).not.toHaveBeenCalled()
		const output = forget.config.outputSchema.parse(result.structuredContent)
		expect(output).toMatchObject({
			success: false,
			status: "confirmation_required",
			pending: [
				{ id: "m1", memory: "User lives in Pune" },
				{ id: "m2", memory: "User prefers tea" },
			],
		})
	})

	it("forgets once called again with the ids and confirm", async () => {
		const { forget, client } = fakeDeps()

		const result = await forget.cb({ ids: ["m1", "m2"], confirm: true }, {})

		expect(client.forgetByIds).toHaveBeenCalledWith(["m1", "m2"])
		expect(client.getMemory).not.toHaveBeenCalled()
		expect(
			forget.config.outputSchema.parse(result.structuredContent),
		).toMatchObject({ success: true, status: "forgotten" })
	})

	it("asks before forgetting an exact content match", async () => {
		const { forget, client } = fakeDeps()

		const result = await forget.cb(
			{ content: "User lives in Pune", confirm: true },
			{},
		)

		expect(client.forgetByIds).not.toHaveBeenCalled()
		expect(result.structuredContent).toMatchObject({
			status: "confirmation_required",
			pending: [{ id: "m1", memory: "User lives in Pune" }],
		})
	})

	it("returns candidates for a fuzzy content match", async () => {
		const { forget, client } = fakeDeps()

		const result = await forget.cb({ content: "where I live" }, {})

		expect(client.forgetByIds).not.toHaveBeenCalled()
		expect(result.structuredContent).toMatchObject({ status: "candidates" })
	})

	it("reports unknown ids without forgetting anything", async () => {
		const { forget, client } = fakeDeps()

		const result = await forget.cb({ ids: ["gone"] }, {})

		expect(client.forgetByIds).not.toHaveBeenCalled()
		expect(result.structuredContent).toMatchObject({
			status: "not_found",
			errors: [{ id: "gone", error: "not found" }],
		})
	})

	it("previews the known ids and flags the unknown ones", async () => {
		const { forget } = fakeDeps()

		const result = await forget.cb({ ids: ["m1", "gone"] }, {})

		expect(result.structuredContent).toMatchObject({
			status: "confirmation_required",
			pending: [{ id: "m1" }],
			errors: [{ id: "gone", error: "not found" }],
		})
	})

	it("rejects an empty id list", async () => {
		const { forget } = fakeDeps()

		const result = await forget.cb({ ids: [" "] }, {})

		expect(result.isError).toBe(true)
	})
})

describe("forget_memory with elicitation", () => {
	it("asks the user before forgetting", async () => {
		const { forget, client } = fakeDeps()

		const result = await forget.cb({ ids: ["m1"] }, elicitingContext())

		expect(client.forgetByIds).not.toHaveBeenCalled()
		expect(isInputRequiredResult(result)).toBe(true)
		expect(result).toMatchObject({ requestState: "m1" })
		expect(JSON.stringify(result)).toContain("User lives in Pune")
	})

	it("ignores a model-supplied confirm and still asks the user", async () => {
		const { forget, client } = fakeDeps()

		const result = await forget.cb(
			{ ids: ["m1"], confirm: true },
			elicitingContext(),
		)

		expect(client.forgetByIds).not.toHaveBeenCalled()
		expect(isInputRequiredResult(result)).toBe(true)
	})

	it("forgets after the user accepts", async () => {
		const { forget, client } = fakeDeps()

		const result = await forget.cb(
			{ ids: ["m1", "m2"] },
			elicitingContext(accept, "m1,m2"),
		)

		expect(client.forgetByIds).toHaveBeenCalledWith(["m1", "m2"])
		expect(result.structuredContent).toMatchObject({ status: "forgotten" })
	})

	it("forgets an exact content match after the user accepts", async () => {
		const { forget, client } = fakeDeps()

		const result = await forget.cb(
			{ content: "User lives in Pune" },
			elicitingContext(accept, "m1"),
		)

		expect(client.forgetByIds).toHaveBeenCalledWith(["m1"])
		expect(result.structuredContent).toMatchObject({ status: "forgotten" })
	})

	it.each([
		{ action: "decline" },
		{ action: "cancel" },
		{ action: "accept", content: { confirm: false } },
	])("keeps the memories when the user answers %o", async (answer) => {
		const { forget, client } = fakeDeps()

		const result = await forget.cb(
			{ ids: ["m1"] },
			elicitingContext(answer, "m1"),
		)

		expect(client.forgetByIds).not.toHaveBeenCalled()
		expect(result.structuredContent).toMatchObject({
			success: false,
			status: "cancelled",
		})
	})

	it("asks again when the ids changed since the user was asked", async () => {
		const { forget, client } = fakeDeps()

		const result = await forget.cb(
			{ ids: ["m1", "m2"] },
			elicitingContext(accept, "m1"),
		)

		expect(client.forgetByIds).not.toHaveBeenCalled()
		expect(isInputRequiredResult(result)).toBe(true)
	})
})
