/** React state management for cancellable, reconnecting Agentic SSE runs. */

import { useState, useRef, useCallback, useEffect } from 'react';
import { streamAgent } from '../utils/api';
import type {
  RunAgentRequest,
  SseEvent,
  OrchestratorResult,
  DoneEventPayload,
  ErrorEventPayload,
} from '../types/agentic';

export interface UseAgenticStreamReturn {
  connected: boolean;
  loading: boolean;
  error: string | null;
  events: SseEvent[];
  currentResult: OrchestratorResult | null;
  startStream: (request: RunAgentRequest) => void;
  stopStream: () => void;
  reset: () => void;
}

export function useAgenticStream(
  maxRetries = 3,
  retryDelay = 2000,
): UseAgenticStreamReturn {
  const [connected, setConnected] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [events, setEvents] = useState<SseEvent[]>([]);
  const [currentResult, setCurrentResult] = useState<OrchestratorResult | null>(null);

  const abortRef = useRef<(() => void) | null>(null);
  const retryCountRef = useRef(0);
  const reconnectTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const requestRef = useRef<RunAgentRequest | null>(null);
  const finishedRef = useRef(true);

  const stopStream = useCallback(() => {
    finishedRef.current = true;
    if (reconnectTimerRef.current) {
      clearTimeout(reconnectTimerRef.current);
      reconnectTimerRef.current = null;
    }
    abortRef.current?.();
    abortRef.current = null;
    requestRef.current = null;
    setConnected(false);
    setLoading(false);
  }, []);

  const reset = useCallback(() => {
    stopStream();
    setEvents([]);
    setError(null);
    setCurrentResult(null);
    retryCountRef.current = 0;
  }, [stopStream]);

  const startStream = useCallback(
    (request: RunAgentRequest) => {
      stopStream();
      setLoading(true);
      setError(null);
      setEvents([]);
      setCurrentResult(null);
      retryCountRef.current = 0;
      finishedRef.current = false;
      requestRef.current = request;

      const isCurrent = (candidate: RunAgentRequest) =>
        requestRef.current === candidate && !finishedRef.current;

      const attemptConnection = async (): Promise<void> => {
        const currentRequest = requestRef.current;
        if (!currentRequest) return;
        const controller = new AbortController();
        abortRef.current = () => controller.abort();

        const handleFailure = (err: Error) => {
          if (!isCurrent(currentRequest)) return;
          setConnected(false);
          if (retryCountRef.current < maxRetries) {
            retryCountRef.current += 1;
            // A retry starts a new POST run; discard partial events from the
            // aborted attempt so the UI never shows duplicate or mixed plans.
            setEvents([]);
            setCurrentResult(null);
            reconnectTimerRef.current = setTimeout(() => {
              if (isCurrent(currentRequest)) void attemptConnection();
            }, retryDelay);
          } else {
            finishedRef.current = true;
            setError(err.message);
            setLoading(false);
          }
        };

        try {
          const abort = await streamAgent(currentRequest, {
            signal: controller.signal,
            onEvent: (event) => {
              if (!isCurrent(currentRequest)) return;
              setEvents((previous) => [...previous, event]);
              if (event.type === 'done') {
                finishedRef.current = true;
                const payload = event.payload as DoneEventPayload;
                setCurrentResult(payload.result);
                setConnected(false);
                setLoading(false);
              } else if (event.type === 'error') {
                finishedRef.current = true;
                const payload = event.payload as ErrorEventPayload;
                setError(payload.message);
                setConnected(false);
                setLoading(false);
              }
            },
            onError: handleFailure,
            onClose: () => {
              if (isCurrent(currentRequest)) {
                handleFailure(new Error('Stream closed before the done event'));
              }
            },
          });

          if (!isCurrent(currentRequest)) {
            abort();
            return;
          }
          abortRef.current = () => {
            controller.abort();
            abort();
          };
          setConnected(true);
        } catch (err) {
          if (controller.signal.aborted) return;
          handleFailure(err instanceof Error ? err : new Error(String(err)));
        }
      };

      void attemptConnection();
    },
    [stopStream, maxRetries, retryDelay],
  );

  useEffect(() => {
    return () => {
      finishedRef.current = true;
      requestRef.current = null;
      if (reconnectTimerRef.current) clearTimeout(reconnectTimerRef.current);
      abortRef.current?.();
    };
  }, []);

  return {
    connected,
    loading,
    error,
    events,
    currentResult,
    startStream,
    stopStream,
    reset,
  };
}
