/** API helpers for the FastAPI Agentic endpoints. */

/// <reference types="vite/client" />

import type {
  ToolsResponse,
  OrchestratorResult,
  RunAgentRequest,
  SseEvent,
  SseEventType,
  PlanEventPayload,
  StepEventPayload,
  DoneEventPayload,
  ErrorEventPayload,
} from '../types/agentic';

// Empty means same-origin, allowing the Vite /agentic proxy and production
// reverse proxy to work without CORS or environment-specific URLs.
const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/$/, '');

export async function getTools(): Promise<ToolsResponse> {
  const response = await fetch(`${API_BASE}/agentic/tools`, {
    headers: { Accept: 'application/json' },
  });
  if (!response.ok) throw await httpError(response);
  return (await response.json()) as ToolsResponse;
}

export async function runAgent(request: RunAgentRequest): Promise<OrchestratorResult> {
  const response = await fetch(`${API_BASE}/agentic/run`, {
    method: 'POST',
    body: buildFormData(request),
  });
  if (!response.ok) throw await httpError(response);
  return parseOrchestratorResult(await response.json());
}

export interface StreamOptions {
  onEvent?: (event: SseEvent) => void;
  onError?: (error: Error) => void;
  onClose?: () => void;
  signal?: AbortSignal;
}

interface SseMessage {
  event?: string;
  data: string;
  id?: string;
}

/** Start a POST SSE request and return its cancellation function. */
export async function streamAgent(
  request: RunAgentRequest,
  options: StreamOptions = {},
): Promise<() => void> {
  const { onEvent, onError, onClose } = options;
  const abortController = new AbortController();
  const response = await fetch(`${API_BASE}/agentic/stream`, {
    method: 'POST',
    body: buildFormData(request),
    headers: { Accept: 'text/event-stream' },
    signal: options.signal ?? abortController.signal,
  });

  if (!response.ok) throw await httpError(response);
  const reader = response.body?.getReader();
  if (!reader) throw new Error('Response body is not readable');

  const processChunk = async (): Promise<void> => {
    const decoder = new TextDecoder();
    let buffer = '';
    let currentEvent: SseMessage = { data: '' };

    const dispatch = () => {
      if (currentEvent.data) handleSseMessage(currentEvent, onEvent, onError);
      currentEvent = { data: '' };
    };

    const consumeLines = (lines: string[]) => {
      for (const rawLine of lines) {
        const line = rawLine.endsWith('\r') ? rawLine.slice(0, -1) : rawLine;
        if (line === '') {
          dispatch();
        } else {
          currentEvent = parseSseLine(line, currentEvent);
        }
      }
    };

    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() ?? '';
        consumeLines(lines);
      }
      buffer += decoder.decode();
      if (buffer) consumeLines(buffer.split('\n'));
      dispatch();
      onClose?.();
    } catch (err) {
      if (err instanceof Error && err.name === 'AbortError') return;
      onError?.(err instanceof Error ? err : new Error(String(err)));
    } finally {
      reader.releaseLock();
    }
  };

  void processChunk();
  return () => abortController.abort();
}

async function httpError(response: Response): Promise<Error> {
  const body = await response.text().catch(() => '');
  let detail = body || response.statusText;
  try {
    const parsed = JSON.parse(body) as { detail?: unknown };
    if (typeof parsed.detail === 'string') detail = parsed.detail;
  } catch {
    // Plain-text and empty HTTP errors are already handled above.
  }
  return new Error(`HTTP ${response.status}: ${detail}`);
}

function parseOrchestratorResult(value: unknown): OrchestratorResult {
  if (!value || typeof value !== 'object') {
    throw new Error('Invalid Agentic response: expected an object');
  }
  const result = value as Partial<OrchestratorResult>;
  if (
    !Array.isArray(result.plan) ||
    !Array.isArray(result.steps) ||
    typeof result.transcript !== 'string' ||
    !result.state ||
    typeof result.state !== 'object'
  ) {
    throw new Error('Invalid Agentic response: result schema does not match the client');
  }
  return result as OrchestratorResult;
}

function buildFormData(request: RunAgentRequest): FormData {
  const formData = new FormData();
  formData.append('image', request.image);
  formData.append('goal', request.goal);
  if (request.max_steps !== undefined) formData.append('max_steps', String(request.max_steps));
  if (request.max_retries !== undefined) formData.append('max_retries', String(request.max_retries));
  if (request.emit_transcript !== undefined) {
    formData.append('emit_transcript', String(request.emit_transcript));
  }
  if (request.max_total_seconds !== undefined) {
    formData.append('max_total_seconds', String(request.max_total_seconds));
  }
  return formData;
}

function parseSseLine(line: string, current: SseMessage): SseMessage {
  if (line.startsWith(':')) return current;
  if (line.startsWith('event:')) return { ...current, event: line.slice(6).trim() };
  if (line.startsWith('data:')) {
    const value = line.slice(5).replace(/^ /, '');
    return { ...current, data: current.data ? `${current.data}\n${value}` : value };
  }
  if (line.startsWith('id:')) return { ...current, id: line.slice(3).trim() };
  return current;
}

function handleSseMessage(
  message: SseMessage,
  onEvent?: (event: SseEvent) => void,
  onError?: (error: Error) => void,
): void {
  if (!message.event || !message.data) return;
  try {
    const payload = JSON.parse(message.data) as unknown;
    switch (message.event) {
      case 'plan':
        onEvent?.({ type: 'plan', payload: payload as PlanEventPayload });
        break;
      case 'step':
        onEvent?.({ type: 'step', payload: payload as StepEventPayload });
        break;
      case 'done':
        onEvent?.({
          type: 'done',
          payload: payload as DoneEventPayload,
        });
        break;
      case 'error':
        onEvent?.({ type: 'error', payload: payload as ErrorEventPayload });
        break;
      default:
        onEvent?.({ type: message.event as SseEventType, payload });
    }
  } catch (err) {
    onError?.(new Error(`Failed to parse SSE event data: ${String(err)}`));
  }
}
