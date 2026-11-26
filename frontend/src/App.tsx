import { useState, useCallback, type ChangeEvent } from 'react'
import type {
  StepRecord,
  AgentState,
  StepEventPayload,
  OrchestratorResult,
} from './types/agentic'
import { ImageUploader } from './components/ImageUploader'
import { GoalInput } from './components/GoalInput'
import { OrchestratorTimeline } from './components/OrchestratorTimeline'
import { AgentStatePanel } from './components/AgentStatePanel'
import { VisualOverlay } from './components/VisualOverlay'
import { TranscriptViewer } from './components/TranscriptViewer'
import { FinalAnswer } from './components/FinalAnswer'
import { TVPChainTree } from './components/TVPChainTree'
import { useAgenticStream } from './hooks/useAgenticStream'
import { parseReplayTrajectories } from './utils/replay'

type TabKey = 'timeline' | 'state' | 'overlay' | 'transcript' | 'tvp' | 'result'

const EMPTY_STATE: AgentState = {
  detected_objects: [],
  extracted_text: [],
  located_regions: [],
  counts: {},
  descriptions: [],
  pending_issues: [],
}

export default function App() {
  const [imageFile, setImageFile] = useState<File | null>(null)
  const [imagePreview, setImagePreview] = useState<string>('')
  const [goal, setGoal] = useState('detect all objects and count the cars')
  const [maxSteps, setMaxSteps] = useState(12)
  const [maxRetries, setMaxRetries] = useState(1)
  const [activeTab, setActiveTab] = useState<TabKey>('timeline')
  const [replayRecords, setReplayRecords] = useState<OrchestratorResult[]>([])
  const [replayIndex, setReplayIndex] = useState(0)
  const [replayError, setReplayError] = useState<string | null>(null)
  const {
    currentResult: streamResult,
    events,
    loading,
    connected,
    error,
    startStream,
    stopStream,
    reset,
  } = useAgenticStream()

  const handleImageChange = useCallback((file: File | null) => {
    setImageFile(file)
    if (file) {
      const reader = new FileReader()
      reader.onload = (event) => setImagePreview(event.target?.result as string)
      reader.readAsDataURL(file)
    } else {
      setImagePreview('')
    }
  }, [])

  const handleRun = useCallback(() => {
    if (!imageFile || !goal.trim()) return
    setReplayRecords([])
    setReplayIndex(0)
    setReplayError(null)
    setActiveTab('timeline')
    startStream({
      image: imageFile,
      goal: goal.trim(),
      max_steps: maxSteps,
      max_retries: maxRetries,
    })
  }, [imageFile, goal, maxSteps, maxRetries, startStream])

  const handleClear = useCallback(() => {
    reset()
    setReplayRecords([])
    setReplayIndex(0)
    setReplayError(null)
    setImageFile(null)
    setImagePreview('')
  }, [reset])

  const handleReplayUpload = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => {
      const file = event.target.files?.[0]
      if (!file) return
      const reader = new FileReader()
      reader.onload = (loadEvent) => {
        try {
          const text = String(loadEvent.target?.result ?? '')
          const parsed = parseReplayTrajectories(text)
          setReplayRecords(parsed)
          setReplayIndex(0)
          setReplayError(null)
          setActiveTab('timeline')
        } catch (err) {
          setReplayError(err instanceof Error ? err.message : '轨迹文件解析失败')
        }
      }
      reader.readAsText(file)
      event.target.value = ''
    },
    [],
  )

  const result = replayRecords.length > 0 ? replayRecords[replayIndex] : streamResult
  const isReplayMode = replayRecords.length > 0

  const streamingSteps: StepRecord[] = events.flatMap((event) =>
    event.type === 'step' ? [(event.payload as StepEventPayload).step] : [],
  )
  const steps = result?.steps ?? streamingSteps
  const agentState = result?.state ?? EMPTY_STATE
  const hasResults = result !== null || steps.length > 0

  const tabs: { key: TabKey; label: string }[] = [
    { key: 'timeline', label: '步骤时间轴' },
    { key: 'state', label: 'AgentState' },
    { key: 'overlay', label: '图像叠加' },
    { key: 'transcript', label: 'Transcript' },
    { key: 'tvp', label: 'TVP 推理链' },
    { key: 'result', label: '最终结果' },
  ]

  return (
    <div className="min-h-screen bg-warm-50">
      <header className="bg-white border-b border-warm-200 sticky top-0 z-10">
        <div className="max-w-7xl mx-auto px-6 py-4 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-lg bg-primary-600 flex items-center justify-center text-white font-bold text-lg">
              FF
            </div>
            <div>
              <h1 className="text-lg font-semibold text-warm-900">FlorenceForge</h1>
              <p className="text-xs text-warm-500">Agentic 多步视觉推理</p>
            </div>
          </div>
          <div className="text-xs text-warm-400">v1.1.0</div>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-6 py-6">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <div className="lg:col-span-4 space-y-5">
            <div className="panel">
              <h2 className="text-sm font-semibold text-warm-700 mb-3 uppercase tracking-wide">输入</h2>
              <ImageUploader onImageChange={handleImageChange} />
              <div className="mt-4"><GoalInput value={goal} onChange={setGoal} /></div>
            </div>

            <div className="panel">
              <h2 className="text-sm font-semibold text-warm-700 mb-3 uppercase tracking-wide">配置</h2>
              <div className="space-y-4">
                <div>
                  <label className="text-xs text-warm-500 block mb-1">最大步骤数</label>
                  <input
                    type="range" min={1} max={20} value={maxSteps}
                    onChange={(event) => setMaxSteps(Number(event.target.value))}
                    className="w-full accent-primary-600"
                  />
                  <div className="text-right text-xs text-warm-500">{maxSteps}</div>
                </div>
                <div>
                  <label className="text-xs text-warm-500 block mb-1">最大重试次数</label>
                  <input
                    type="range" min={0} max={5} value={maxRetries}
                    onChange={(event) => setMaxRetries(Number(event.target.value))}
                    className="w-full accent-primary-600"
                  />
                  <div className="text-right text-xs text-warm-500">{maxRetries}</div>
                </div>
              </div>

              <div className="mt-5 flex gap-2">
                <button
                  onClick={loading ? stopStream : handleRun}
                  disabled={!imageFile || !goal.trim()}
                  className="btn-primary flex-1"
                >
                  {loading ? '■ 停止推理' : '🚀 运行'}
                </button>
                <button onClick={handleClear} className="btn-secondary">🗑️ 清空</button>
              </div>
              {(connected || loading) && (
                <p className="mt-3 text-xs text-primary-600" role="status">
                  {connected ? '流式连接已建立，正在接收步骤…' : '正在连接或重试…'}
                </p>
              )}
              {error && (
                <div className="mt-3 p-3 bg-rose-50 text-rose-700 text-sm rounded-lg border border-rose-200" role="alert">
                  {error}
                </div>
              )}
            </div>

            {imagePreview && (
              <div className="panel">
                <h2 className="text-sm font-semibold text-warm-700 mb-2">图像预览</h2>
                <img src={imagePreview} alt="preview" className="w-full rounded-lg border border-warm-200" />
              </div>
            )}

            <div className="panel">
              <div className="flex items-center justify-between mb-2">
                <h2 className="text-sm font-semibold text-warm-700 uppercase tracking-wide">
                  离线轨迹回放
                </h2>
                {isReplayMode && (
                  <span className="text-xs px-2 py-0.5 rounded bg-primary-50 text-primary-700">
                    {replayIndex + 1} / {replayRecords.length}
                  </span>
                )}
              </div>
              <p className="text-xs text-warm-500 mb-3">
                导入导出的 JSON / JSONL 推理轨迹，无需连接后端即可复盘步骤与推理链。
              </p>
              <label className="btn-secondary inline-flex items-center justify-center w-full cursor-pointer text-sm">
                导入轨迹文件 (.json / .jsonl)
                <input
                  type="file"
                  accept=".json,.jsonl,application/json"
                  onChange={handleReplayUpload}
                  className="hidden"
                />
              </label>
              {isReplayMode && (
                <div className="mt-3 space-y-2">
                  <p className="text-xs text-warm-700 truncate" title={result?.goal}>
                    目标: {result?.goal}
                  </p>
                  <div className="flex gap-2">
                    <button
                      type="button"
                      onClick={() => setReplayIndex((i) => Math.max(0, i - 1))}
                      disabled={replayIndex === 0}
                      className="btn-secondary flex-1 text-xs"
                    >
                      上一条
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        setReplayIndex((i) => Math.min(replayRecords.length - 1, i + 1))
                      }
                      disabled={replayIndex >= replayRecords.length - 1}
                      className="btn-secondary flex-1 text-xs"
                    >
                      下一条
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setReplayRecords([])
                        setReplayIndex(0)
                      }}
                      className="btn-secondary text-xs"
                    >
                      退出
                    </button>
                  </div>
                </div>
              )}
              {replayError && (
                <div className="mt-2 p-2 bg-rose-50 text-rose-700 text-xs rounded border border-rose-200" role="alert">
                  {replayError}
                </div>
              )}
            </div>
          </div>

          <div className="lg:col-span-8 space-y-5">
            {hasResults ? (
              <>
                <div className="flex flex-wrap gap-1 bg-warm-100 p-1 rounded-lg">
                  {tabs.map((tab) => (
                    <button
                      key={tab.key}
                      onClick={() => setActiveTab(tab.key)}
                      className={`px-3 py-1.5 text-sm rounded-md transition-colors ${
                        activeTab === tab.key
                          ? 'bg-white text-warm-900 shadow-sm font-medium'
                          : 'text-warm-500 hover:text-warm-700'
                      }`}
                    >
                      {tab.label}
                    </button>
                  ))}
                </div>

                {activeTab === 'timeline' && (
                  <div className="panel">
                    <OrchestratorTimeline steps={steps} activeStepIndex={steps.length - 1} />
                  </div>
                )}
                {activeTab === 'state' && (
                  <div className="panel"><AgentStatePanel state={agentState} /></div>
                )}
                {activeTab === 'overlay' && imagePreview && steps.length > 0 && (
                  <div className="panel">
                    <VisualOverlay imageSrc={imagePreview} step={steps[steps.length - 1]} />
                  </div>
                )}
                {activeTab === 'transcript' && (
                  <div className="panel">
                    {result ? <TranscriptViewer transcript={result.transcript} /> : <p className="text-sm text-warm-500">完整 Transcript 将在推理结束后显示。</p>}
                  </div>
                )}
                {activeTab === 'tvp' && (
                  <div className="panel space-y-4">
                    {result ? <TVPChainTree transcript={result.transcript} /> : <p className="text-sm text-warm-500">TVP 推理链将在推理结束后显示。</p>}
                  </div>
                )}
                {activeTab === 'result' && (
                  <div className="panel">
                    {result ? (
                      <FinalAnswer answer={result.final_answer} success={result.success} state={result.state} />
                    ) : (
                      <p className="text-sm text-warm-500">最终结果将在推理结束后显示。</p>
                    )}
                  </div>
                )}
              </>
            ) : (
              <div className="panel min-h-[400px] flex flex-col items-center justify-center text-warm-400">
                <div className="text-4xl mb-3">{loading ? '⏳' : '🎨'}</div>
                <p className="text-lg font-medium text-warm-600 mb-1">
                  {loading ? '正在建立推理连接…' : '上传图像并输入目标'}
                </p>
                <p className="text-sm text-warm-400">系统将自动分解任务、调用工具并验证结果</p>
              </div>
            )}
          </div>
        </div>
      </main>
    </div>
  )
}
