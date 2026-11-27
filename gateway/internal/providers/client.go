package providers

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"sync"
	"time"
)

type CircuitBreakerState int

const (
	StateClosed CircuitBreakerState = iota
	StateHalfOpen
	StateOpen
)

type CircuitBreaker struct {
	state          CircuitBreakerState
	failureCount   int
	threshold      int
	lastFailure    time.Time
	cooldownPeriod time.Duration
	mu             sync.Mutex
}

func NewCircuitBreaker(threshold int, cooldown time.Duration) *CircuitBreaker {
	return &CircuitBreaker{
		state:          StateClosed,
		threshold:      threshold,
		cooldownPeriod: cooldown,
	}
}

func (cb *CircuitBreaker) Allow() bool {
	cb.mu.Lock()
	defer cb.mu.Unlock()

	now := time.Now()
	if cb.state == StateOpen {
		if now.Sub(cb.lastFailure) > cb.cooldownPeriod {
			cb.state = StateHalfOpen
			return true
		}
		return false
	}
	return true
}

func (cb *CircuitBreaker) RecordSuccess() {
	cb.mu.Lock()
	defer cb.mu.Unlock()
	cb.failureCount = 0
	cb.state = StateClosed
}

func (cb *CircuitBreaker) RecordFailure() {
	cb.mu.Lock()
	defer cb.mu.Unlock()
	cb.failureCount++
	cb.lastFailure = time.Now()
	if cb.failureCount >= cb.threshold {
		cb.state = StateOpen
	}
}

type InferenceClient struct {
	backendURL string
	httpClient *http.Client
	cb         *CircuitBreaker
}

func NewInferenceClient(backendURL string) *InferenceClient {
	return &InferenceClient{
		backendURL: backendURL,
		httpClient: &http.Client{
			Timeout: 120 * time.Second,
			Transport: &http.Transport{
				MaxIdleConns:        100,
				MaxIdleConnsPerHost: 20,
				IdleConnTimeout:     90 * time.Second,
			},
		},
		cb: NewCircuitBreaker(3, 10*time.Second),
	}
}

type GeneratePayload struct {
	Model        string  `json:"model"`
	Prompt       string  `json:"prompt"`
	MaxTokens    int     `json:"max_tokens"`
	Temperature  float64 `json:"temperature"`
	TopP         float64 `json:"top_p"`
	Stream       bool    `json:"stream"`
	SystemPrompt string  `json:"system_prompt,omitempty"`
}

type TelemetryData struct {
	InputTokens     int     `json:"input_tokens"`
	TokensGenerated int     `json:"tokens_generated"`
	TTFTMs          float64 `json:"ttft_ms"`
	TotalDurationMs float64 `json:"total_duration_ms"`
	TokensPerSecond float64 `json:"tokens_per_second"`
	IsMock          bool    `json:"is_mock"`
}

type GenerateResult struct {
	Model     string        `json:"model"`
	Response  string        `json:"response"`
	Telemetry TelemetryData `json:"telemetry"`
}

func (c *InferenceClient) Generate(ctx context.Context, payload GeneratePayload) (*GenerateResult, error) {
	if !c.cb.Allow() {
		return nil, errors.New("circuit breaker is OPEN: backend is currently unavailable")
	}

	body, err := json.Marshal(payload)
	if err != nil {
		return nil, err
	}

	req, err := http.NewRequestWithContext(ctx, "POST", fmt.Sprintf("%s/v1/generate", c.backendURL), bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := c.httpClient.Do(req)
	if err != nil {
		c.cb.RecordFailure()
		return nil, fmt.Errorf("backend request failed: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		c.cb.RecordFailure()
		errBytes, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("backend error (HTTP %d): %s", resp.StatusCode, string(errBytes))
	}

	c.cb.RecordSuccess()
	var res GenerateResult
	if err := json.NewDecoder(resp.Body).Decode(&res); err != nil {
		return nil, err
	}
	return &res, nil
}

type StreamChunk struct {
	Token        string         `json:"token"`
	Index        int            `json:"index"`
	FinishReason *string        `json:"finish_reason"`
	Telemetry    *TelemetryData `json:"telemetry,omitempty"`
	Error        *string        `json:"error,omitempty"`
}

func (c *InferenceClient) GenerateStream(ctx context.Context, payload GeneratePayload, chunkChan chan<- StreamChunk) error {
	defer close(chunkChan)

	if !c.cb.Allow() {
		return errors.New("circuit breaker is OPEN: backend is currently unavailable")
	}

	payload.Stream = true
	body, err := json.Marshal(payload)
	if err != nil {
		return err
	}

	req, err := http.NewRequestWithContext(ctx, "POST", fmt.Sprintf("%s/v1/generate_stream", c.backendURL), bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := c.httpClient.Do(req)
	if err != nil {
		c.cb.RecordFailure()
		return fmt.Errorf("streaming connection failed: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		c.cb.RecordFailure()
		errBytes, _ := io.ReadAll(resp.Body)
		return fmt.Errorf("backend streaming error (HTTP %d): %s", resp.StatusCode, string(errBytes))
	}

	c.cb.RecordSuccess()

	reader := bufio.NewReader(resp.Body)
	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		default:
		}

		line, err := reader.ReadBytes('\n')
		if err != nil {
			if errors.Is(err, io.EOF) {
				break
			}
			return err
		}

		line = bytes.TrimSpace(line)
		if len(line) == 0 {
			continue
		}

		if bytes.HasPrefix(line, []byte("data: ")) {
			payloadBytes := bytes.TrimPrefix(line, []byte("data: "))
			if bytes.Equal(payloadBytes, []byte("[DONE]")) {
				break
			}

			var chunk StreamChunk
			if err := json.Unmarshal(payloadBytes, &chunk); err == nil {
				chunkChan <- chunk
			}
		}
	}
	return nil
}
