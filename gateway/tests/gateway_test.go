package tests

import (
	"context"
	"net/http/httptest"
	"testing"
	"time"

	"inferencegate/gateway/internal/admission"
	"inferencegate/gateway/internal/providers"
	"inferencegate/gateway/internal/routing"
	"inferencegate/gateway/internal/scheduler"
)

func TestTokenBucketAdmission(t *testing.T) {
	adm := admission.NewAdmissionController(10.0, 3)
	req := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	req.RemoteAddr = "127.0.0.1:12345"

	// 3 requests should succeed (burst)
	for i := 0; i < 3; i++ {
		if err := adm.ValidateRequest(req, "test prompt", 100); err != nil {
			t.Fatalf("Request %d unexpectedly rejected: %v", i, err)
		}
	}

	// 4th immediate request should exceed burst capacity
	if err := adm.ValidateRequest(req, "test prompt", 100); err == nil {
		t.Fatalf("Expected rate limit rejection on 4th burst request")
	}

	// Empty prompt rejection
	if err := adm.ValidateRequest(req, "", 100); err == nil {
		t.Fatalf("Expected rejection on empty prompt")
	}

	// Exorbitant token limit rejection
	if err := adm.ValidateRequest(req, "prompt", 99999); err == nil {
		t.Fatalf("Expected rejection on excessive max_tokens")
	}
}

func TestCircuitBreaker(t *testing.T) {
	cb := providers.NewCircuitBreaker(3, 50*time.Millisecond)

	if !cb.Allow() {
		t.Fatal("Initial state should be allowed")
	}

	// Record 3 failures to trip
	cb.RecordFailure()
	cb.RecordFailure()
	cb.RecordFailure()

	if cb.Allow() {
		t.Fatal("Circuit breaker should be OPEN after 3 failures")
	}

	// Wait for cooldown
	time.Sleep(60 * time.Millisecond)
	if !cb.Allow() {
		t.Fatal("Circuit breaker should allow trial in HalfOpen after cooldown")
	}

	cb.RecordSuccess()
	if !cb.Allow() {
		t.Fatal("Circuit breaker should be closed after success")
	}
}

func TestSchedulerFIFO(t *testing.T) {
	sched := scheduler.NewInferenceScheduler(scheduler.PolicyFIFO, 2, 10)
	defer sched.Stop()

	executed := 0
	task := &scheduler.Task{
		ID: "task-1",
		Execute: func(ctx context.Context) error {
			executed++
			return nil
		},
	}

	ctx, cancel := context.WithTimeout(context.Background(), 1*time.Second)
	defer cancel()

	if err := sched.Submit(ctx, task); err != nil {
		t.Fatalf("Submit failed: %v", err)
	}

	if executed != 1 {
		t.Fatalf("Expected executed count 1, got %d", executed)
	}
}

func TestSchedulerDeadlineExpiration(t *testing.T) {
	sched := scheduler.NewInferenceScheduler(scheduler.PolicyDeadlineAware, 1, 10)
	defer sched.Stop()

	// Task already expired
	expiredTask := &scheduler.Task{
		ID:       "task-expired",
		Deadline: time.Now().Add(-10 * time.Millisecond),
		Execute: func(ctx context.Context) error {
			return nil
		},
	}

	ctx, cancel := context.WithTimeout(context.Background(), 200*time.Millisecond)
	defer cancel()

	err := sched.Submit(ctx, expiredTask)
	if err == nil {
		t.Fatal("Expected error due to expired deadline")
	}
}

func TestRouterConstraintEnforcement(t *testing.T) {
	rtr := routing.NewRouterClient("")

	// Test 1: Require Local should exclude cloud providers
	req := routing.RouteRequest{
		Prompt:       "Secret proprietary internal data",
		RequireLocal: true,
		Strategy:     "adaptive",
	}

	dec, err := rtr.Route(context.Background(), req)
	if err != nil {
		t.Fatalf("Route failed: %v", err)
	}

	if dec.SelectedModel == "mock-cloud-tier1-frontier" || dec.SelectedModel == "mock-cloud-tier2-fast" {
		t.Fatalf("Privacy violation: cloud model selected when RequireLocal=true: %s", dec.SelectedModel)
	}

	// Test 2: Always cheapest
	reqCheapest := routing.RouteRequest{
		Prompt:   "General inquiry",
		Strategy: "always_cheapest",
	}
	decCheapest, _ := rtr.Route(context.Background(), reqCheapest)
	if decCheapest.EstimatedCostUSD != 0.0 {
		t.Fatalf("Always cheapest should pick 0.0 cost local model, got %s ($%.4f)", decCheapest.SelectedModel, decCheapest.EstimatedCostUSD)
	}
}
