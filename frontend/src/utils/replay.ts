import type { AgentState, OrchestratorResult } from '../types/agentic'

const DEFAULT_AGENT_STATE: AgentState = {
  detected_objects: [],
  extracted_text: [],
  located_regions: [],
  counts: {},
  descriptions: [],
  pending_issues: [],
}

function normalizeRecord(raw: unknown): OrchestratorResult {
  if (!raw || typeof raw !== 'object') {
    throw new Error('轨迹记录必须为 JSON 对象')
  }
  const obj = raw as Record<string, unknown>
  const candidate =
    obj.result && typeof obj.result === 'object'
      ? (obj.result as Record<string, unknown>)
      : obj

  if (typeof candidate.goal !== 'string' || !Array.isArray(candidate.steps)) {
    throw new Error('轨迹记录缺少必需字段: goal 或 steps')
  }

  const rawState =
    candidate.state && typeof candidate.state === 'object'
      ? (candidate.state as Partial<AgentState>)
      : {}

  return {
    goal: candidate.goal,
    plan: Array.isArray(candidate.plan) ? candidate.plan : [],
    steps: candidate.steps,
    state: {
      detected_objects: Array.isArray(rawState.detected_objects)
        ? rawState.detected_objects
        : DEFAULT_AGENT_STATE.detected_objects,
      extracted_text: Array.isArray(rawState.extracted_text)
        ? rawState.extracted_text
        : DEFAULT_AGENT_STATE.extracted_text,
      located_regions: Array.isArray(rawState.located_regions)
        ? rawState.located_regions
        : DEFAULT_AGENT_STATE.located_regions,
      counts:
        rawState.counts && typeof rawState.counts === 'object'
          ? rawState.counts
          : DEFAULT_AGENT_STATE.counts,
      descriptions: Array.isArray(rawState.descriptions)
        ? rawState.descriptions
        : DEFAULT_AGENT_STATE.descriptions,
      pending_issues: Array.isArray(rawState.pending_issues)
        ? rawState.pending_issues
        : DEFAULT_AGENT_STATE.pending_issues,
    },
    final_answer:
      typeof candidate.final_answer === 'string' ? candidate.final_answer : '',
    transcript:
      typeof candidate.transcript === 'string' ? candidate.transcript : '',
    success: typeof candidate.success === 'boolean' ? candidate.success : true,
  }
}

export function parseReplayTrajectories(rawText: string): OrchestratorResult[] {
  const trimmed = rawText.trim()
  if (!trimmed) {
    throw new Error('轨迹文件内容为空')
  }

  try {
    const parsed = JSON.parse(trimmed) as unknown
    if (Array.isArray(parsed)) {
      if (parsed.length === 0) {
        throw new Error('轨迹数组为空')
      }
      return parsed.map(normalizeRecord)
    }
    return [normalizeRecord(parsed)]
  } catch (jsonErr) {
    const lines = trimmed
      .split(/\r?\n/)
      .map((line) => line.trim())
      .filter(Boolean)
    if (lines.length <= 1) {
      throw jsonErr instanceof Error ? jsonErr : new Error('无法解析轨迹文件')
    }
    return lines.map((line) => normalizeRecord(JSON.parse(line)))
  }
}
