/**
 * Agentic HTTP types.
 * Keep aligned with florence_forge/deployment/agentic_api.py response models.
 */

export interface ToolCall {
  intent: string;
  task_name: string;
  text_input?: string | null;
}

export interface StepRecord {
  sub_task_index: number;
  intent: string;
  tool_call: ToolCall;
  raw_output: string;
  parsed: Record<string, unknown>;
  verified: boolean;
  issues: string[];
  attempts: number;
  transcript: string;
  visualization?: string | null;
}

export interface AgentState {
  detected_objects: Array<{ box: number[]; via: string }>;
  extracted_text: string[];
  located_regions: Array<{ box: number[]; via: string }>;
  counts: Record<string, number>;
  descriptions: string[];
  pending_issues: string[];
}

export interface PlanStep {
  index: number;
  goal: string;
  intent: string;
  text_input?: string | null;
}

export interface OrchestratorResult {
  goal: string;
  plan: PlanStep[];
  steps: StepRecord[];
  state: AgentState;
  final_answer: string;
  transcript: string;
  success: boolean;
}

export interface ToolInfo {
  intent: string;
  task_name: string;
  needs_text_input: boolean;
  output_kind: string;
  description: string;
  keywords: string[];
  prompt: string;
}

export interface ToolsResponse {
  tools: ToolInfo[];
  count: number;
}

export type SseEventType = 'plan' | 'step' | 'done' | 'error';

export interface SseEvent<T = unknown> {
  type: SseEventType;
  payload: T;
}

export interface PlanEventPayload {
  type?: 'plan';
  goal: string;
  sub_tasks: PlanStep[];
  rationale: string;
}

export interface StepEventPayload {
  type?: 'step';
  step: StepRecord;
}

export interface DoneEventPayload {
  type?: 'done';
  result: OrchestratorResult;
}

export interface ErrorEventPayload {
  message: string;
  code?: string;
}

export interface RunAgentRequest {
  image: File;
  goal: string;
  max_steps?: number;
  max_retries?: number;
  emit_transcript?: boolean;
  max_total_seconds?: number;
}
