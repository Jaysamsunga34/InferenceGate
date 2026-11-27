package routing

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"sync"
	"time"
)

type RouteRequest struct {
	Prompt          string   `json:"prompt"`
	MaxTokens       int      `json:"max_tokens"`
	Strategy        string   `json:"strategy"` // "adaptive", "always_strongest", "always_cheapest", "round_robin", "rule_based"
	MaxBudgetUSD    float64  `json:"max_budget_usd"`
	TargetLatencyMs float64  `json:"target_latency_ms"`
	MinQuality      float64  `json:"min_quality"`
	RequireLocal    bool     `json:"require_local"`
	CandidateModels []string `json:"candidate_models,omitempty"`
}

type ModelAssessment struct {
	ModelID             string   `json:"model_id"`
	PredictedQuality    float64  `json:"predicted_quality"`
	PredictedLatencyMs  float64  `json:"predicted_latency_ms"`
	EstimatedCostUSD    float64  `json:"estimated_cost_usd"`
	EstimatedMemoryMB   int      `json:"estimated_memory_mb"`
	IsLocal             bool     `json:"is_local"`
	IsFeasible          bool     `json:"is_feasible"`
	ExclusionReasons    []string `json:"exclusion_reasons"`
	UtilityScore        float64  `json:"utility_score"`
}

type RouteDecision struct {
	SelectedModel       string                     `json:"selected_model"`
	StrategyUsed        string                     `json:"strategy_used"`
	SelectionReason     string                     `json:"selection_reason"`
	PredictedLatencyMs  float64                    `json:"predicted_latency_ms"`
	PredictedQuality    float64                    `json:"predicted_quality"`
	EstimatedCostUSD    float64                    `json:"estimated_cost_usd"`
	CandidateAssessments map[string]ModelAssessment `json:"candidate_assessments"`
	ExcludedCandidates  map[string][]string        `json:"excluded_candidates"`
	TaskClassification  string                     `json:"task_classification"`
}

type RouterClient struct {
	mlRouterURL string
	httpClient  *http.Client
	rrIndex     int
	rrMu        sync.Mutex
}

func NewRouterClient(mlRouterURL string) *RouterClient {
	return &RouterClient{
		mlRouterURL: mlRouterURL,
		httpClient: &http.Client{
			Timeout: 2 * time.Second, // Fast router timeout
		},
	}
}

// Route decides the optimal model for the request. Calls Python ML Router if available; falls back to internal logic.
func (c *RouterClient) Route(ctx context.Context, req RouteRequest) (*RouteDecision, error) {
	if c.mlRouterURL != "" {
		decision, err := c.callMLRouter(ctx, req)
		if err == nil {
			return decision, nil
		}
		// If remote ML router failed or is down, gracefully fallback to local routing logic
	}
	return c.fallbackRoute(req), nil
}

func (c *RouterClient) callMLRouter(ctx context.Context, req RouteRequest) (*RouteDecision, error) {
	data, err := json.Marshal(req)
	if err != nil {
		return nil, err
	}
	httpReq, err := http.NewRequestWithContext(ctx, "POST", fmt.Sprintf("%s/v1/route", c.mlRouterURL), bytes.NewReader(data))
	if err != nil {
		return nil, err
	}
	httpReq.Header.Set("Content-Type", "application/json")

	resp, err := c.httpClient.Do(httpReq)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("router HTTP error: %d", resp.StatusCode)
	}

	var decision RouteDecision
	if err := json.NewDecoder(resp.Body).Decode(&decision); err != nil {
		return nil, err
	}
	return &decision, nil
}

func (c *RouterClient) fallbackRoute(req RouteRequest) *RouteDecision {
	strategy := req.Strategy
	if strategy == "" {
		strategy = "adaptive"
	}

	// Classify task lightly if ML router is absent
	taskClass := classifyPromptBaseline(req.Prompt)

	candidates := []ModelAssessment{
		{
			ModelID:            "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
			PredictedQuality:   0.62,
			PredictedLatencyMs: 120.0,
			EstimatedCostUSD:   0.000,
			EstimatedMemoryMB:  420,
			IsLocal:            true,
			IsFeasible:         true,
			ExclusionReasons:   []string{},
		},
		{
			ModelID:            "mlx-community/Qwen2.5-0.5B-Instruct-8bit",
			PredictedQuality:   0.68,
			PredictedLatencyMs: 160.0,
			EstimatedCostUSD:   0.000,
			EstimatedMemoryMB:  680,
			IsLocal:            true,
			IsFeasible:         true,
			ExclusionReasons:   []string{},
		},
		{
			ModelID:            "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
			PredictedQuality:   0.79,
			PredictedLatencyMs: 280.0,
			EstimatedCostUSD:   0.000,
			EstimatedMemoryMB:  1150,
			IsLocal:            true,
			IsFeasible:         true,
			ExclusionReasons:   []string{},
		},
		{
			ModelID:            "mock-cloud-tier2-fast",
			PredictedQuality:   0.83,
			PredictedLatencyMs: 220.0,
			EstimatedCostUSD:   0.0012,
			EstimatedMemoryMB:  0,
			IsLocal:            false,
			IsFeasible:         true,
			ExclusionReasons:   []string{},
		},
		{
			ModelID:            "mock-cloud-tier1-frontier",
			PredictedQuality:   0.94,
			PredictedLatencyMs: 450.0,
			EstimatedCostUSD:   0.0075,
			EstimatedMemoryMB:  0,
			IsLocal:            false,
			IsFeasible:         true,
			ExclusionReasons:   []string{},
		},
	}

	// Filter by constraints
	excluded := make(map[string][]string)
	assessments := make(map[string]ModelAssessment)

	for i := range candidates {
		m := &candidates[i]
		if req.RequireLocal && !m.IsLocal {
			m.IsFeasible = false
			m.ExclusionReasons = append(m.ExclusionReasons, "violates privacy constraint (requires local inference)")
		}
		if req.MaxBudgetUSD > 0 && m.EstimatedCostUSD > req.MaxBudgetUSD {
			m.IsFeasible = false
			m.ExclusionReasons = append(m.ExclusionReasons, fmt.Sprintf("cost $%.4f exceeds budget $%.4f", m.EstimatedCostUSD, req.MaxBudgetUSD))
		}
		if req.TargetLatencyMs > 0 && m.PredictedLatencyMs > req.TargetLatencyMs*1.5 {
			// Soft constraint penalization in utility below
		}
		if req.MinQuality > 0 && m.PredictedQuality < req.MinQuality {
			m.IsFeasible = false
			m.ExclusionReasons = append(m.ExclusionReasons, fmt.Sprintf("quality %.2f below minimum %.2f", m.PredictedQuality, req.MinQuality))
		}

		if !m.IsFeasible {
			excluded[m.ModelID] = m.ExclusionReasons
		}

		// Compute utility: U = 1.0 * Quality - 0.4 * NormCost - 0.3 * NormLatency
		normCost := m.EstimatedCostUSD / 0.010
		normLatency := m.PredictedLatencyMs / 500.0
		m.UtilityScore = (1.0 * m.PredictedQuality) - (0.35 * normCost) - (0.25 * normLatency)

		assessments[m.ModelID] = *m
	}

	selectedModel := "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
	reason := "default fallback"

	switch strategy {
	case "always_strongest":
		for _, m := range candidates {
			if m.IsFeasible && m.PredictedQuality > assessments[selectedModel].PredictedQuality {
				selectedModel = m.ModelID
				reason = "selected model with maximum quality score among feasible candidates"
			}
		}

	case "always_cheapest":
		cheapestCost := 999.0
		for _, m := range candidates {
			if m.IsFeasible && m.EstimatedCostUSD < cheapestCost {
				cheapestCost = m.EstimatedCostUSD
				selectedModel = m.ModelID
				reason = "selected model with lowest estimated cost"
			}
		}

	case "round_robin":
		c.rrMu.Lock()
		idx := c.rrIndex % len(candidates)
		c.rrIndex++
		c.rrMu.Unlock()
		selectedModel = candidates[idx].ModelID
		reason = fmt.Sprintf("round robin selection (turn %d)", idx)

	case "rule_based":
		if taskClass == "reasoning" || taskClass == "coding" {
			selectedModel = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
			reason = fmt.Sprintf("rule-based routing: high-complexity task (%s) directed to 1.5B model", taskClass)
		} else {
			selectedModel = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
			reason = fmt.Sprintf("rule-based routing: lightweight task (%s) directed to 0.5B model", taskClass)
		}

	case "adaptive":
		bestUtility := -999.0
		for _, m := range candidates {
			if m.IsFeasible && m.UtilityScore > bestUtility {
				bestUtility = m.UtilityScore
				selectedModel = m.ModelID
				reason = fmt.Sprintf("constrained utility maximization (score: %.3f, task: %s)", bestUtility, taskClass)
			}
		}
	}

	chosen := assessments[selectedModel]
	return &RouteDecision{
		SelectedModel:        selectedModel,
		StrategyUsed:         strategy,
		SelectionReason:      reason,
		PredictedLatencyMs:   chosen.PredictedLatencyMs,
		PredictedQuality:     chosen.PredictedQuality,
		EstimatedCostUSD:     chosen.EstimatedCostUSD,
		CandidateAssessments: assessments,
		ExcludedCandidates:   excluded,
		TaskClassification:   taskClass,
	}
}

func classifyPromptBaseline(prompt string) string {
	lower := strings.ToLower(prompt)
	if strings.Contains(lower, "def ") || strings.Contains(lower, "function") || strings.Contains(lower, "code") || strings.Contains(lower, "class ") || strings.Contains(lower, "import ") {
		return "coding"
	}
	if strings.Contains(lower, "calculate") || strings.Contains(lower, "solve") || strings.Contains(lower, "math") || strings.Contains(lower, "theorem") || strings.Contains(lower, "probability") || strings.Contains(lower, "+") {
		return "reasoning"
	}
	if strings.Contains(lower, "summarize") || strings.Contains(lower, "tldr") || strings.Contains(lower, "summary") {
		return "summarization"
	}
	return "general"
}
