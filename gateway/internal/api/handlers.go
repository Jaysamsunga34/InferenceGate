package api

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"

	"inferencegate/gateway/internal/admission"
	"inferencegate/gateway/internal/config"
	"inferencegate/gateway/internal/providers"
	"inferencegate/gateway/internal/routing"
	"inferencegate/gateway/internal/scheduler"
	"inferencegate/gateway/internal/telemetry"
)

type ChatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type InferenceGatePolicy struct {
	Strategy        string  `json:"strategy,omitempty"`
	MaxBudgetUSD    float64 `json:"max_budget_usd,omitempty"`
	TargetLatencyMs float64 `json:"target_latency_ms,omitempty"`
	MinQuality      float64 `json:"min_quality,omitempty"`
	RequireLocal    bool    `json:"require_local,omitempty"`
}

type ChatCompletionRequest struct {
	Model         string               `json:"model"`
	Messages      []ChatMessage        `json:"messages"`
	MaxTokens     int                  `json:"max_tokens,omitempty"`
	Temperature   float64              `json:"temperature,omitempty"`
	TopP          float64              `json:"top_p,omitempty"`
	Stream        bool                 `json:"stream,omitempty"`
	InferenceGate *InferenceGatePolicy `json:"inferencegate,omitempty"`
}

type RequestLogEntry struct {
	ID                 string    `json:"id"`
	Timestamp          time.Time `json:"timestamp"`
	PromptHash         string    `json:"prompt_hash"`
	SelectedModel      string    `json:"selected_model"`
	Strategy           string    `json:"strategy"`
	TaskCategory       string    `json:"task_category"`
	PredictedLatencyMs float64   `json:"predicted_latency_ms"`
	ActualDurationMs   float64   `json:"actual_duration_ms"`
	TTFTMs             float64   `json:"ttft_ms"`
	TokensGenerated    int       `json:"tokens_generated"`
	TokensPerSecond    float64   `json:"tokens_per_second"`
	EstimatedCostUSD   float64   `json:"estimated_cost_usd"`
	IsMock             bool      `json:"is_mock"`
	Status             string    `json:"status"`
}

type GatewayHandler struct {
	cfg         *config.Config
	admission   *admission.AdmissionController
	provider    *providers.InferenceClient
	router      *routing.RouterClient
	scheduler   *scheduler.InferenceScheduler
	auditLogs   []RequestLogEntry
	auditMu     sync.RWMutex
	maxLogs     int
}

func NewGatewayHandler(cfg *config.Config, adm *admission.AdmissionController, prov *providers.InferenceClient, rtr *routing.RouterClient, sched *scheduler.InferenceScheduler) *GatewayHandler {
	return &GatewayHandler{
		cfg:       cfg,
		admission: adm,
		provider:  prov,
		router:    rtr,
		scheduler: sched,
		auditLogs: make([]RequestLogEntry, 0, 200),
		maxLogs:   200,
	}
}

func (h *GatewayHandler) logRequest(entry RequestLogEntry) {
	h.auditMu.Lock()
	defer h.auditMu.Unlock()
	if len(h.auditLogs) >= h.maxLogs {
		h.auditLogs = h.auditLogs[1:]
	}
	h.auditLogs = append(h.auditLogs, entry)
}

func (h *GatewayHandler) HandleChatCompletions(w http.ResponseWriter, r *http.Request) {
	t0 := time.Now()
	if r.Method != http.MethodPost {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}

	r.Body = http.MaxBytesReader(w, r.Body, 1<<20) // 1 MB max request body
	bodyBytes, err := io.ReadAll(r.Body)
	if err != nil {
		http.Error(w, "Failed to read request body", http.StatusBadRequest)
		return
	}

	var req ChatCompletionRequest
	if err := json.Unmarshal(bodyBytes, &req); err != nil {
		http.Error(w, fmt.Sprintf("Invalid JSON: %v", err), http.StatusBadRequest)
		return
	}

	// Extract prompt from messages
	var promptBuilder strings.Builder
	for _, m := range req.Messages {
		if m.Role == "user" {
			promptBuilder.WriteString(m.Content)
			promptBuilder.WriteString("\n")
		}
	}
	prompt := strings.TrimSpace(promptBuilder.String())

	maxTokens := req.MaxTokens
	if maxTokens <= 0 {
		maxTokens = 128
	}

	// Route policy
	policy := req.InferenceGate
	if policy == nil {
		policy = &InferenceGatePolicy{Strategy: "adaptive"}
	}

	// Admission control validation
	if err := h.admission.ValidateRequest(r, prompt, maxTokens); err != nil {
		telemetry.GlobalMetrics.RecordAdmissionRejection()
		http.Error(w, fmt.Sprintf(`{"error":{"message":"%s","type":"admission_error"}}`, err.Error()), http.StatusTooManyRequests)
		return
	}

	// Atomic Budget Reservation
	budgetResID, err := h.admission.ReserveBudget(policy.MaxBudgetUSD)
	if err != nil {
		telemetry.GlobalMetrics.RecordAdmissionRejection()
		http.Error(w, fmt.Sprintf(`{"error":{"message":"%s","type":"budget_reservation_error"}}`, err.Error()), http.StatusTooManyRequests)
		return
	}
	defer h.admission.ReleaseBudget(budgetResID)

	routeReq := routing.RouteRequest{
		Prompt:          prompt,
		MaxTokens:       maxTokens,
		Strategy:        policy.Strategy,
		MaxBudgetUSD:    policy.MaxBudgetUSD,
		TargetLatencyMs: policy.TargetLatencyMs,
		MinQuality:      policy.MinQuality,
		RequireLocal:    policy.RequireLocal,
	}

	var selectedModel string
	var decision *routing.RouteDecision
	if req.Model != "" && req.Model != "auto" {
		selectedModel = req.Model
	} else {
		dec, err := h.router.Route(r.Context(), routeReq)
		if err != nil {
			http.Error(w, fmt.Sprintf("Routing error: %v", err), http.StatusInternalServerError)
			return
		}
		decision = dec
		selectedModel = dec.SelectedModel
	}

	// Atomic Memory Reservation for local models
	var memResID string
	if decision != nil {
		if chosen, ok := decision.CandidateAssessments[selectedModel]; ok && chosen.IsLocal {
			mID, err := h.admission.ReserveMemory(selectedModel, chosen.EstimatedMemoryMB)
			if err != nil {
				telemetry.GlobalMetrics.RecordAdmissionRejection()
				http.Error(w, fmt.Sprintf(`{"error":{"message":"%s","type":"memory_reservation_error"}}`, err.Error()), http.StatusServiceUnavailable)
				return
			}
			memResID = mID
		}
	}
	defer h.admission.ReleaseMemory(memResID)

	// OpenTelemetry W3C Trace Context Propagation
	traceID := r.Header.Get("traceparent")
	if traceID == "" {
		traceID = fmt.Sprintf("00-%016x%016x-%016x-01", time.Now().UnixNano(), time.Now().Unix(), time.Now().UnixNano()&0xFFFFFFFFFFFFFFF)
	}
	w.Header().Set("X-Trace-ID", traceID)
	w.Header().Set("traceparent", traceID)

	// Prepare response headers for transparency & explainability
	w.Header().Set("X-InferenceGate-Selected-Model", selectedModel)
	if decision != nil {
		w.Header().Set("X-InferenceGate-Strategy", decision.StrategyUsed)
		w.Header().Set("X-InferenceGate-Selection-Reason", decision.SelectionReason)
		w.Header().Set("X-InferenceGate-Predicted-Latency-Ms", fmt.Sprintf("%.2f", decision.PredictedLatencyMs))
		w.Header().Set("X-InferenceGate-Task-Category", decision.TaskClassification)
	}

	// Create prompt hash for secure audit logging (no raw prompt stored)
	hasher := sha256.New()
	hasher.Write([]byte(prompt))
	promptHash := hex.EncodeToString(hasher.Sum(nil))[:16]

	reqID := fmt.Sprintf("chatcmpl-%d", time.Now().UnixNano())

	// Handle SSE streaming
	if req.Stream {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		w.Header().Set("Connection", "keep-alive")
		w.Header().Set("X-Accel-Buffering", "no")

		flusher, ok := w.(http.Flusher)
		if !ok {
			http.Error(w, "Streaming unsupported", http.StatusInternalServerError)
			return
		}

		chunkChan := make(chan providers.StreamChunk, 64)
		genPayload := providers.GeneratePayload{
			Model:       selectedModel,
			Prompt:      prompt,
			MaxTokens:   maxTokens,
			Temperature: req.Temperature,
			TopP:        req.TopP,
			Stream:      true,
		}

		task := &scheduler.Task{
			ID: reqID,
			Execute: func(ctx context.Context) error {
				return h.provider.GenerateStream(ctx, genPayload, chunkChan)
			},
		}

		// Run through scheduler
		go func() {
			if err := h.scheduler.Submit(r.Context(), task); err != nil {
				telemetry.GlobalMetrics.RecordRequest(selectedModel, policy.Strategy, time.Since(t0), 0, 0, false)
			}
		}()

		var ttft float64
		var tokenCount int
		var isMock bool
		var tps float64

		for chunk := range chunkChan {
			if chunk.Telemetry != nil {
				ttft = chunk.Telemetry.TTFTMs
				tokenCount = chunk.Telemetry.TokensGenerated
				tps = chunk.Telemetry.TokensPerSecond
				isMock = chunk.Telemetry.IsMock
			}

			if chunk.Token != "" {
				openAIChunk := map[string]interface{}{
					"id":      reqID,
					"object":  "chat.completion.chunk",
					"created": time.Now().Unix(),
					"model":   selectedModel,
					"choices": []map[string]interface{}{
						{
							"index": 0,
							"delta": map[string]string{
								"content": chunk.Token,
							},
							"finish_reason": chunk.FinishReason,
						},
					},
				}
				data, _ := json.Marshal(openAIChunk)
				fmt.Fprintf(w, "data: %s\n\n", string(data))
				flusher.Flush()
			}
		}

		fmt.Fprintf(w, "data: [DONE]\n\n")
		flusher.Flush()

		duration := time.Since(t0)
		telemetry.GlobalMetrics.RecordRequest(selectedModel, policy.Strategy, duration, ttft, int64(tokenCount), true)

		h.logRequest(RequestLogEntry{
			ID:                 reqID,
			Timestamp:          time.Now(),
			PromptHash:         promptHash,
			SelectedModel:      selectedModel,
			Strategy:           policy.Strategy,
			TaskCategory:       "general",
			PredictedLatencyMs: 0,
			ActualDurationMs:   float64(duration.Milliseconds()),
			TTFTMs:             ttft,
			TokensGenerated:    tokenCount,
			TokensPerSecond:    tps,
			EstimatedCostUSD:   0.0,
			IsMock:             isMock,
			Status:             "completed",
		})
		return
	}

	// Non-streaming execution
	genPayload := providers.GeneratePayload{
		Model:       selectedModel,
		Prompt:      prompt,
		MaxTokens:   maxTokens,
		Temperature: req.Temperature,
		TopP:        req.TopP,
		Stream:      false,
	}

	var genResult *providers.GenerateResult
	task := &scheduler.Task{
		ID: reqID,
		Execute: func(ctx context.Context) error {
			res, err := h.provider.Generate(ctx, genPayload)
			if err != nil {
				return err
			}
			genResult = res
			return nil
		},
	}

	if err := h.scheduler.Submit(r.Context(), task); err != nil {
		telemetry.GlobalMetrics.RecordRequest(selectedModel, policy.Strategy, time.Since(t0), 0, 0, false)
		http.Error(w, fmt.Sprintf(`{"error":{"message":"%s","type":"scheduler_error"}}`, err.Error()), http.StatusServiceUnavailable)
		return
	}

	duration := time.Since(t0)
	telemetry.GlobalMetrics.RecordRequest(selectedModel, policy.Strategy, duration, genResult.Telemetry.TTFTMs, int64(genResult.Telemetry.TokensGenerated), true)

	openAIResp := map[string]interface{}{
		"id":      reqID,
		"object":  "chat.completion",
		"created": time.Now().Unix(),
		"model":   selectedModel,
		"choices": []map[string]interface{}{
			{
				"index": 0,
				"message": map[string]string{
					"role":    "assistant",
					"content": genResult.Response,
				},
				"finish_reason": "stop",
			},
		},
		"usage": map[string]int{
			"prompt_tokens":     genResult.Telemetry.InputTokens,
			"completion_tokens": genResult.Telemetry.TokensGenerated,
			"total_tokens":      genResult.Telemetry.InputTokens + genResult.Telemetry.TokensGenerated,
		},
		"inferencegate_telemetry": genResult.Telemetry,
	}

	h.logRequest(RequestLogEntry{
		ID:                 reqID,
		Timestamp:          time.Now(),
		PromptHash:         promptHash,
		SelectedModel:      selectedModel,
		Strategy:           policy.Strategy,
		TaskCategory:       "general",
		PredictedLatencyMs: 0,
		ActualDurationMs:   float64(duration.Milliseconds()),
		TTFTMs:             genResult.Telemetry.TTFTMs,
		TokensGenerated:    genResult.Telemetry.TokensGenerated,
		TokensPerSecond:    genResult.Telemetry.TokensPerSecond,
		EstimatedCostUSD:   0.0,
		IsMock:             genResult.Telemetry.IsMock,
		Status:             "completed",
	})

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(openAIResp)
}

func (h *GatewayHandler) HandleRoutePreview(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}

	r.Body = http.MaxBytesReader(w, r.Body, 1<<20) // 1 MB max request body
	var req routing.RouteRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, fmt.Sprintf("Invalid JSON: %v", err), http.StatusBadRequest)
		return
	}

	decision, err := h.router.Route(r.Context(), req)
	if err != nil {
		http.Error(w, fmt.Sprintf("Routing error: %v", err), http.StatusInternalServerError)
		return
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(decision)
}

func (h *GatewayHandler) HandleListModels(w http.ResponseWriter, r *http.Request) {
	models := []map[string]interface{}{
		{"id": "auto", "object": "model", "owned_by": "inferencegate"},
		{"id": "mlx-community/Qwen2.5-0.5B-Instruct-4bit", "object": "model", "owned_by": "local-mlx"},
		{"id": "mlx-community/Qwen2.5-0.5B-Instruct-8bit", "object": "model", "owned_by": "local-mlx"},
		{"id": "mlx-community/Qwen2.5-1.5B-Instruct-4bit", "object": "model", "owned_by": "local-mlx"},
		{"id": "mock-cloud-tier2-fast", "object": "model", "owned_by": "mock-cloud"},
		{"id": "mock-cloud-tier1-frontier", "object": "model", "owned_by": "mock-cloud"},
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{
		"object": "list",
		"data":   models,
	})
}

func (h *GatewayHandler) HandleRequestsAudit(w http.ResponseWriter, r *http.Request) {
	h.auditMu.RLock()
	defer h.auditMu.RUnlock()

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{
		"total": len(h.auditLogs),
		"logs":  h.auditLogs,
	})
}

func (h *GatewayHandler) HandleHealth(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]string{
		"status": "healthy",
		"time":   time.Now().Format(time.RFC3339),
	})
}

func (h *GatewayHandler) HandleReady(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]string{
		"status": "ready",
	})
}
