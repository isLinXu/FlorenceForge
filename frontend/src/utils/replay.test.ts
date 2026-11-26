import { describe, expect, it } from 'vitest'
import { parseReplayTrajectories } from './replay'

const SAMPLE_RECORD = {
  goal: 'count cars in the street',
  plan: [{ index: 0, goal: 'detect cars', intent: 'detect', text_input: 'car' }],
  steps: [
    {
      sub_task_index: 0,
      intent: 'detect',
      tool_call: { intent: 'detect', task_name: 'OD', text_input: 'car' },
      raw_output: '<OD>car<loc_10><loc_20><loc_100><loc_200>',
      parsed: { count: 1 },
      verified: true,
      issues: [],
      attempts: 1,
      transcript: '<DECOMPOSE>detect cars</DECOMPOSE>',
    },
  ],
  state: {
    detected_objects: [{ box: [10, 20, 100, 200], via: 'OD' }],
    extracted_text: [],
    located_regions: [],
    counts: { car: 1 },
    descriptions: [],
    pending_issues: [],
  },
  final_answer: '1 car detected',
  transcript: '<DONE>1 car detected</DONE>',
  success: true,
}

describe('parseReplayTrajectories', () => {
  it('parses a single OrchestratorResult JSON object', () => {
    const records = parseReplayTrajectories(JSON.stringify(SAMPLE_RECORD))
    expect(records).toHaveLength(1)
    expect(records[0].goal).toBe('count cars in the street')
    expect(records[0].steps).toHaveLength(1)
  })

  it('parses a wrapped SSE done payload', () => {
    const records = parseReplayTrajectories(
      JSON.stringify({ type: 'done', result: SAMPLE_RECORD }),
    )
    expect(records).toHaveLength(1)
    expect(records[0].final_answer).toBe('1 car detected')
  })

  it('parses multi-line JSONL trajectories', () => {
    const second = { ...SAMPLE_RECORD, goal: 'read sign text', success: false }
    const jsonl = `${JSON.stringify(SAMPLE_RECORD)}\n${JSON.stringify(second)}\n`
    const records = parseReplayTrajectories(jsonl)
    expect(records).toHaveLength(2)
    expect(records[1].goal).toBe('read sign text')
    expect(records[1].success).toBe(false)
  })

  it('rejects empty or invalid payloads', () => {
    expect(() => parseReplayTrajectories('   ')).toThrow()
    expect(() => parseReplayTrajectories(JSON.stringify({ foo: 'bar' }))).toThrow()
  })
})
