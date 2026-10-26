import { afterEach, describe, expect, it, vi } from 'vitest';
import { runAgent, streamAgent } from './api';
import type { OrchestratorResult, SseEvent } from '../types/agentic';

const result: OrchestratorResult = {
  goal: 'describe',
  plan: [],
  steps: [],
  state: {
    detected_objects: [],
    extracted_text: [],
    located_regions: [],
    counts: {},
    descriptions: [],
    pending_issues: [],
  },
  final_answer: 'a photo',
  transcript: '<DONE>ok</DONE>',
  success: true,
};

function request() {
  return { image: new File(['image'], 'test.png', { type: 'image/png' }), goal: 'describe' };
}

afterEach(() => vi.unstubAllGlobals());

describe('Agentic API contract', () => {
  it('uses the same-origin endpoint and validates the result envelope', async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify(result), { status: 200 }),
    );
    vi.stubGlobal('fetch', fetchMock);

    await expect(runAgent(request())).resolves.toEqual(result);
    expect(fetchMock.mock.calls[0][0]).toBe('/agentic/run');
  });

  it('rejects malformed result payloads instead of casting them', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ steps: [] }), { status: 200 }),
    ));
    await expect(runAgent(request())).rejects.toThrow('result schema');
  });

  it('parses named SSE events across chunks, CRLF and multiline data', async () => {
    const encoder = new TextEncoder();
    const frames = [
      'event: plan\r\ndata: {"goal":"describe",\r\n',
      'data: "sub_tasks":[],"rationale":"ok"}\r\n\r\n',
      `event: done\ndata: ${JSON.stringify({ result })}\n\n`,
    ];
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        for (const frame of frames) controller.enqueue(encoder.encode(frame));
        controller.close();
      },
    });
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(
      new Response(stream, { status: 200 }),
    ));

    const events: SseEvent[] = [];
    const closed = new Promise<void>((resolve) => {
      void streamAgent(request(), {
        onEvent: (event) => events.push(event),
        onClose: resolve,
      });
    });
    await closed;

    expect(events.map((event) => event.type)).toEqual(['plan', 'done']);
    expect(events[0].payload).toMatchObject({ goal: 'describe', rationale: 'ok' });
  });

  it('propagates connection failures to the retrying hook', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new Error('offline')));
    await expect(streamAgent(request())).rejects.toThrow('offline');
  });
});
